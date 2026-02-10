import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from networks.blocks import count_parameters, get_scalar_embedding, nonlinearity, Normalize, Attn3DBlock, ResnetBlock, Upsample, Downsample, ResnetBlockTt, StyleConv3DBlock, MappingBlock

##########################################
###### Naive UNet3D with 2 encoders ######
##########################################

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            # nn.BatchNorm3d(out_channels),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            # nn.BatchNorm3d(out_channels),
            nn.LeakyReLU(negative_slope=0.1, inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DownBlock, self).__init__()
        self.down_conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.double_conv = ConvBlock(out_channels, out_channels)

    def forward(self, x):
        x = self.down_conv(x)
        x = self.double_conv(x)
        return x


class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpBlock, self).__init__()
        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.double_conv = ConvBlock(in_channels, out_channels)

    def forward(self, x1, x2, x3):
        x1 = self.up(x1)
        x = torch.cat([x1, x2, x3], dim=1)
        return self.double_conv(x)



class UpBlockm(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpBlockm, self).__init__()
        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.double_conv = ConvBlock(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x = torch.cat([x1, x2], dim=1)
        return self.double_conv(x)




# baseline encoder-decoder UNet
class BaseUNet3D(nn.Module):
    def __init__(self, in_channels, out_channels, depth, init_features=32):
        super(BaseUNet3D, self).__init__()
        self.depth = depth
        features = init_features
        self.encoder_blocks = nn.ModuleList([ConvBlock(in_channels, features)])
        self.decoder_blocks = nn.ModuleList()
        # Encoder path
        for _ in range(depth):
            self.encoder_blocks.append(DownBlock(features, features * 2))
            features *= 2
        # Decoder path
        for _ in range(depth):
            self.decoder_blocks.append(UpBlockm(int(1.5*features), features // 2))
            features //= 2
        self.out_conv = nn.Conv3d(init_features, out_channels, kernel_size=1)

    def forward(self, x_pet):
        encoder_outputs = []
        
        # Encoder path
        for block in self.encoder_blocks:
            x_pet = block(x_pet)
            encoder_outputs.append(x_pet)
        x = encoder_outputs.pop()
        for idx, block in enumerate(self.decoder_blocks):
            x1 = encoder_outputs.pop()
            x = block(x, x1)  
        out = self.out_conv(x)
        return out



# Dual-encoder
class UNet3D(nn.Module):
    def __init__(self, in_channels1, in_channels2, out_channels, depth, init_features=32):
        super(UNet3D, self).__init__()
        self.depth = depth
        features = init_features
        self.encoder_blocks_1 = nn.ModuleList([ConvBlock(in_channels1, features)])
        self.encoder_blocks_2 = nn.ModuleList([ConvBlock(in_channels2, features)])
        self.decoder_blocks = nn.ModuleList()
        # Encoder path
        for _ in range(depth):
            self.encoder_blocks_1.append(DownBlock(features, features * 2))
            self.encoder_blocks_2.append(DownBlock(features, features * 2))
            features *= 2
        self.channel_match_conv = nn.Conv3d(features*2, features, kernel_size=1)
        # Decoder path
        for _ in range(depth):
            self.decoder_blocks.append(UpBlock(2 * features, features // 2))
            features //= 2
        self.out_conv = nn.Conv3d(init_features, out_channels, kernel_size=1)

    def forward(self, x_pet, x_dm):
        encoder_outputs_1 = []
        encoder_outputs_2 = []
        
        # Encoder path
        for block in self.encoder_blocks_1:
            x_pet = block(x_pet)
            encoder_outputs_1.append(x_pet)
        for block in self.encoder_blocks_2:
            x_dm = block(x_dm)
            encoder_outputs_2.append(x_dm)

        # Decoder path
        x = torch.cat([x_pet, x_dm], dim=1)
        x = self.channel_match_conv(x)
        for idx, block in enumerate(self.decoder_blocks):
            x = block(x, encoder_outputs_1[-idx - 2], encoder_outputs_2[-idx - 2])  # -idx - 2 because we start from the deepest layer
        out = self.out_conv(x)
        return out



# Dual-encoder
class UNet3DwA(UNet3D):
    def __init__(self, in_channels1, in_channels2, out_channels, depth, init_features=32):
        super().__init__(in_channels1, in_channels2, out_channels, depth, init_features)
        self.out_conv = nn.Identity()
        self.inj_act_dim = init_features * 4
        self.mapping_block = MappingBlock(self.inj_act_dim, n_layers=4)
        self.out_conv2 = StyleConv3DBlock(self.inj_act_dim, init_features, init_features)
        self.out_conv3 = nn.Conv3d(init_features, out_channels, kernel_size=1)
        
    def forward(self, x_pet, x_dm, inj_act):
        y = super().forward(x_pet, x_dm)
        if len(inj_act.shape) == 1:
            inj_act = inj_act.unsqueeze(1) # [N, 1]
        inj_act = inj_act.repeat(1, self.inj_act_dim) # [N, latent_dim]
        inj_act_vec = self.mapping_block(inj_act)
        y = self.out_conv2(y, inj_act_vec)
        return self.out_conv3(y)
    


# Triple-encoder
class ResUNet3D_3E(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True):
        super(ResUNet3D_3E, self).__init__()
        self.depth = depth
        self.use_attn = use_attn

        use_norm = False
        
        self.conv_ins = nn.ModuleList([
            ResnetBlock(in_channels=in_ch, out_channels=init_ch, dropout=dropout, use_norm=use_norm),
            ResnetBlock(in_channels=in_ch, out_channels=init_ch, dropout=dropout, use_norm=use_norm),
            ResnetBlock(in_channels=in_ch, out_channels=init_ch, dropout=dropout, use_norm=use_norm),
        ])
        self.encoder_conv_blocks = nn.ModuleList([
            nn.ModuleList(),
            nn.ModuleList(),
            nn.ModuleList(),
        ])
        self.encoder_down_blocks = nn.ModuleList([
            nn.ModuleList(),
            nn.ModuleList(),
            nn.ModuleList(),
        ])
        
        self.decoder_conv_blocks = nn.ModuleList()
        self.decoder_up_blocks = nn.ModuleList()
        

        # Encoder path
        for d in range(depth):
            n_in = init_ch*(2**d)
            n_out = 2 * n_in
            for e in range(3):
                self.encoder_down_blocks[e].append(Downsample(n_in, with_conv=True))
                self.encoder_conv_blocks[e].append(ResnetBlock(in_channels=n_in, out_channels=n_out, dropout=dropout, use_norm=use_norm))
            

        n_btnk = init_ch * (2**depth)
        if use_attn == True:
            self.attn_btnk = Attn3DBlock(in_channels=3*n_btnk)
        self.btnk_conv = ResnetBlock(in_channels=3*n_btnk, out_channels=n_btnk, dropout=dropout, use_norm=use_norm)
        
        # Decoder path
        for d in range(depth-1, -1, -1):
            n_in = init_ch*(2**(d+1))
            n_out = n_in // 2
            self.decoder_up_blocks.append(Upsample(n_in, with_conv=True, out_channels=n_out))
            self.decoder_conv_blocks.append(ResnetBlock(in_channels=4*n_out, out_channels=n_out, dropout=dropout, use_norm=use_norm))
            
        self.out_conv = nn.Conv3d(init_ch, out_ch, kernel_size=1)


    def forward(self, x1, x2, x3):
        encoder_outputs = [
            [],
            [],
            [],
        ]
        # Encoder path
        xs = [x1, x2, x3]
        xs_ = []
        for i in range(3):
            x = self.conv_ins[i](xs[i])
            for d in range(self.depth):
                encoder_outputs[i].append(x)
                x = self.encoder_down_blocks[i][d](x)
                x = self.encoder_conv_blocks[i][d](x)
            xs_.append(x)
        

        # Decoder path
        x = torch.cat(xs_, dim=1)
        if self.use_attn == True:
            x = self.attn_btnk(x)
        x = self.btnk_conv(x)
        
        for i in range(self.depth):
            j = -(i+1)
            x = self.decoder_up_blocks[i](x)
            x = torch.cat([x, encoder_outputs[0][j], encoder_outputs[1][j], encoder_outputs[2][j]], dim=1)
            x = self.decoder_conv_blocks[i](x)

        out = self.out_conv(x)
        
        return out



# Triple-encoder
class UNet3D_3E(nn.Module):
    def __init__(self, in_channels, out_channels, depth, init_features=32):
        super(UNet3D_3E, self).__init__()
        self.depth = depth
        features = init_features
        self.encoder_blocks_1 = nn.ModuleList([ConvBlock(in_channels, features)])
        self.encoder_blocks_2 = nn.ModuleList([ConvBlock(in_channels, features)])
        self.encoder_blocks_3 = nn.ModuleList([ConvBlock(in_channels, features)])
        self.decoder_blocks = nn.ModuleList()
        # Encoder path
        for _ in range(depth):
            self.encoder_blocks_1.append(DownBlock(features, features * 2))
            self.encoder_blocks_2.append(DownBlock(features, features * 2))
            self.encoder_blocks_3.append(DownBlock(features, features * 2))
            features *= 2
        self.channel_match_conv = nn.Conv3d(features*3, features, kernel_size=1)
        # Decoder path
        for _ in range(depth):
            self.decoder_blocks.append(UpBlockm(int(2.5*features), features // 2))
            features //= 2
        self.out_conv = nn.Conv3d(init_features, out_channels, kernel_size=1)

    def forward(self, x_pet, x_ct, x_dm):
        encoder_outputs_1 = []
        encoder_outputs_2 = []
        encoder_outputs_3 = []
        
        # Encoder path
        for block in self.encoder_blocks_1:
            x_pet = block(x_pet)
            encoder_outputs_1.append(x_pet)
        for block in self.encoder_blocks_2:
            x_ct = block(x_ct)
            encoder_outputs_2.append(x_ct)
        for block in self.encoder_blocks_3:
            x_dm = block(x_dm)
            encoder_outputs_3.append(x_dm)

        # Decoder path
        x = torch.cat([x_pet, x_ct, x_dm], dim=1)
        x = self.channel_match_conv(x)
        for idx, block in enumerate(self.decoder_blocks):
            x2 = torch.cat([encoder_outputs_1[-idx - 2], encoder_outputs_2[-idx - 2], encoder_outputs_3[-idx - 2]], dim=1)
            x = block(x, x2)  # -idx - 2 because we start from the deepest layer
        out = self.out_conv(x)
        return out


    
    
###################################
###### ResUNet3D + Attention ######
###################################
  

# Dual-encoder
class ResAttnUNet3D(nn.Module):
    def __init__(self, in_ch1, in_ch2, out_ch, depth=4, init_ch=32, dropout=0.0, min_attn_depth=4):
        super(ResAttnUNet3D, self).__init__()
        self.depth = depth

        self.init_ch = init_ch
        
        self.conv_in1 = ResnetBlock(in_channels=in_ch1, out_channels=init_ch, dropout=dropout)
        self.conv_in2 = ResnetBlock(in_channels=in_ch2, out_channels=init_ch, dropout=dropout)
        self.encoder_conv_blocks_1 = nn.ModuleList()
        self.encoder_down_blocks_1 = nn.ModuleList()
        self.encoder_conv_blocks_2 = nn.ModuleList()
        self.encoder_down_blocks_2 = nn.ModuleList()
        self.decoder_conv_blocks = nn.ModuleList()
        self.decoder_up_blocks = nn.ModuleList()
        

        # Encoder path
        for d in range(depth):
            n_in = init_ch*(2**d)
            n_out = 2 * n_in
            
                
            self.encoder_down_blocks_1.append(Downsample(n_in, with_conv=True))
            self.encoder_down_blocks_2.append(Downsample(n_in, with_conv=True))
            
            if d >= min_attn_depth:
                self.encoder_conv_blocks_1.append(nn.Sequential(
                    ResnetBlock(in_channels=n_in, out_channels=n_out, dropout=dropout),
                    Attn3DBlock(in_channels=n_out)
                ))
                self.encoder_conv_blocks_2.append(nn.Sequential(
                    ResnetBlock(in_channels=n_in, out_channels=n_out, dropout=dropout),
                    Attn3DBlock(in_channels=n_out)
                ))
            else:
                self.encoder_conv_blocks_1.append(ResnetBlock(in_channels=n_in, out_channels=n_out, dropout=dropout))
                self.encoder_conv_blocks_2.append(ResnetBlock(in_channels=n_in, out_channels=n_out, dropout=dropout))
            

        n_btnk = init_ch * (2**depth)
        self.btnk_conv = nn.Sequential(
            ResnetBlock(in_channels=2*n_btnk, out_channels=n_btnk, dropout=dropout),
            Attn3DBlock(in_channels=n_btnk)
        )
        
        # Decoder path
        for d in range(depth-1, -1, -1):
            n_in = init_ch*(2**(d+1))
            n_out = n_in // 2
            self.decoder_up_blocks.append(Upsample(n_in, with_conv=False))
            if d >= min_attn_depth:
                self.decoder_conv_blocks.append(nn.Sequential(
                    ResnetBlock(in_channels=2*n_in, out_channels=n_out, dropout=dropout),
                    Attn3DBlock(in_channels=n_out)
                ))
            else:
                self.decoder_conv_blocks.append(ResnetBlock(in_channels=2*n_in, out_channels=n_out, dropout=dropout))
            
        self.out_conv = nn.Conv3d(init_ch, out_ch, kernel_size=1)


    def forward(self, x1, x2):
        encoder_outputs_1 = []
        encoder_outputs_2 = []
        x1 = self.conv_in1(x1)
        x2 = self.conv_in2(x2)
        
        # Encoder path
        for i in range(self.depth):
            encoder_outputs_1.append(x1)
            x1 = self.encoder_down_blocks_1[i](x1)
            x1 = self.encoder_conv_blocks_1[i](x1)
            
            encoder_outputs_2.append(x2)
            x2 = self.encoder_down_blocks_2[i](x2)
            x2 = self.encoder_conv_blocks_2[i](x2)
            
            

        # Decoder path
        x = torch.cat([x1, x2], dim=1)
        x = self.btnk_conv(x)
        
        for i in range(self.depth):
            e = -(i+1)
            x = self.decoder_up_blocks[i](x)
            # print(x.shape, encoder_outputs_1[e].shape, encoder_outputs_2[e].shape)
            x = torch.cat([x, encoder_outputs_1[e], encoder_outputs_2[e]], dim=1)
            x = self.decoder_conv_blocks[i](x)

        out = self.out_conv(x)
        
        return out



# Dual-encoder
class ResAttnUNet3DwA(ResAttnUNet3D):
    def __init__(self, in_ch1, in_ch2, out_ch, depth=4, init_ch=32, dropout=0.0, min_attn_depth=4):
        super().__init__(in_ch1, in_ch2, out_ch, depth, init_ch, dropout, min_attn_depth)
        self.out_conv = nn.Identity()
        self.inj_act_dim = init_ch * 4
        self.mapping_block = MappingBlock(self.inj_act_dim, n_layers=4)
        self.out_conv2 = StyleConv3DBlock(self.inj_act_dim, init_ch, init_ch)
        self.out_conv3 = nn.Conv3d(self.init_ch, out_ch, kernel_size=1)
        
    def forward(self, x1, x2, inj_act):
        _y = super().forward(x1, x2)
        if len(inj_act.shape) == 1:
            inj_act = inj_act.unsqueeze(1) # [N, 1]
        inj_act = inj_act.repeat(1, self.inj_act_dim) # [N, latent_dim]
        inj_act_vec = self.mapping_block(inj_act)
        y = self.out_conv2(_y, inj_act_vec)
        return self.out_conv3(y)







###################################
###### ResUNet3D + timestamp ######
###################################




class ResUNet3D_2EwT(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True):
        super(ResUNet3D_2EwT, self).__init__()
        self.depth = depth
        self.use_attn = use_attn

        temb_ch = init_ch * 4  
        self.temb_ch = temb_ch
        self.init_ch = init_ch
        use_norm = True
        
        self.conv_ins = nn.ModuleList([
            ResnetBlockTt(in_channels=in_ch, out_channels=init_ch, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm),
            ResnetBlockTt(in_channels=in_ch, out_channels=init_ch, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm),
        ])
        self.encoder_conv_blocks = nn.ModuleList([
            nn.ModuleList(),
            nn.ModuleList(),
        ])
        self.encoder_down_blocks = nn.ModuleList([
            nn.ModuleList(),
            nn.ModuleList(),
        ])
        
        self.decoder_conv_blocks = nn.ModuleList()
        self.decoder_up_blocks = nn.ModuleList()
        
        # timestep embedding
        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([
            torch.nn.Linear(in_features=init_ch, out_features=temb_ch),
            torch.nn.Linear(in_features=temb_ch, out_features=temb_ch),
        ])

        # Encoder path
        for d in range(depth):
            n_in = init_ch*(2**d)
            n_out = 2 * n_in
            for e in range(2):
                self.encoder_down_blocks[e].append(Downsample(n_in, with_conv=True))
                self.encoder_conv_blocks[e].append(ResnetBlockTt(in_channels=n_in, out_channels=n_out, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm))
            

        n_btnk = init_ch * (2**depth)
        if use_attn == True:
            self.attn_btnk = Attn3DBlock(in_channels=2*n_btnk)
        self.btnk_conv = ResnetBlockTt(in_channels=2*n_btnk, out_channels=n_btnk, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm)
        
        # Decoder path
        for d in range(depth-1, -1, -1):
            n_in = init_ch*(2**(d+1))
            n_out = n_in // 2
            self.decoder_up_blocks.append(Upsample(n_in, with_conv=True, out_channels=n_out))
            self.decoder_conv_blocks.append(ResnetBlockTt(in_channels=3*n_out, out_channels=n_out, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm))
            
        self.out_conv = nn.Conv3d(init_ch, out_ch, kernel_size=1)


    def forward(self, x1, x2, t):
        encoder_outputs = [
            [],
            [],
        ]
        # timestep embedding
        temb = get_scalar_embedding(t, self.init_ch)  # t: mapping from idx_in_batch to timestep
        # temb (B, ch) (32, 128)
        temb = self.temb.dense[0](temb)
        temb = nonlinearity(temb)
        # temb (B, temb_ch) (32, 512)
        temb = self.temb.dense[1](temb)
        
        # Encoder path
        xs = [x1, x2]
        xs_ = []
        for i in range(2):
            x = self.conv_ins[i](xs[i], temb)
            for d in range(self.depth):
                encoder_outputs[i].append(x)
                x = self.encoder_down_blocks[i][d](x)
                x = self.encoder_conv_blocks[i][d](x, temb)
            xs_.append(x)
        

        # Decoder path
        x = torch.cat(xs_, dim=1)
        if self.use_attn == True:
            x = self.attn_btnk(x)
        x = self.btnk_conv(x, temb)
        
        for i in range(self.depth):
            j = -(i+1)
            x = self.decoder_up_blocks[i](x)
            x = torch.cat([x, encoder_outputs[0][j], encoder_outputs[1][j]], dim=1)
            x = self.decoder_conv_blocks[i](x, temb)

        out = self.out_conv(x)
        
        return out




class ResUNet3D_2EwTwA(ResUNet3D_2EwT):
    def __init__(self, in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True):
        super().__init__(in_ch, out_ch, depth, init_ch, dropout, use_attn)
        self.out_conv = nn.Identity()
        self.inj_act_dim = init_ch * 4
        self.mapping_block = MappingBlock(self.inj_act_dim, n_layers=4)
        self.out_conv2 = StyleConv3DBlock(self.inj_act_dim, self.init_ch, self.init_ch//2)
        self.out_conv3 = nn.Conv3d(self.init_ch//2, out_ch, kernel_size=1)
        
    def forward(self, x1, x2, t, inj_act):
        _y = super().forward(x1, x2, t)
        if len(inj_act.shape) == 1:
            inj_act = inj_act.unsqueeze(1) # [N, 1]
        inj_act = inj_act.repeat(1, self.inj_act_dim) # [N, latent_dim]
        inj_act_vec = self.mapping_block(inj_act)
        y = self.out_conv2(_y, inj_act_vec)
        return self.out_conv3(y)
    


class ResUNet3D_2EwTwA_CF(ResUNet3D_2EwT):
    def __init__(self, in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True, out_scale=1.0):
        super().__init__(in_ch, out_ch, depth, init_ch, dropout, use_attn)
        self.out_conv = nn.Identity()
        self.inj_act_dim = init_ch * 4
        self.mapping_block = MappingBlock(self.inj_act_dim, n_layers=4)
        self.out_conv2 = StyleConv3DBlock(self.inj_act_dim, self.init_ch, self.init_ch//2)
        self.out_conv3 = nn.Conv3d(self.init_ch//2, out_ch, kernel_size=1)
        self.out_scale = out_scale
        
    def forward(self, x1, x2, t, inj_act):
        _y = super().forward(x1, x2, t)
        if len(inj_act.shape) == 1:
            inj_act = inj_act.unsqueeze(1) # [N, 1]
        inj_act = inj_act.repeat(1, self.inj_act_dim) # [N, latent_dim]
        inj_act_vec = self.mapping_block(inj_act)
        y_cf = self.out_conv2(_y, inj_act_vec)
        y_cf = self.out_conv3(y_cf)
        y = y_cf * x1 * t[:,None,None,None,None] * 2.0 / np.log(2) * self.out_scale
        return y
        
        

class ResUNet3D_2EwTwA_CFLinearT(ResUNet3D_2EwT):
    def __init__(self, in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True, out_scale=1.0):
        super().__init__(in_ch, out_ch, depth, init_ch, dropout, use_attn)
        self.out_conv = nn.Identity()
        self.inj_act_dim = init_ch * 4
        self.mapping_block = MappingBlock(self.inj_act_dim, n_layers=4)
        self.out_conv2 = StyleConv3DBlock(self.inj_act_dim, self.init_ch, self.init_ch//2)
        self.out_conv3 = nn.Conv3d(self.init_ch//2, out_ch, kernel_size=1)
        self.out_scale = out_scale  
        self.Ta = nn.Parameter(torch.tensor(1.0))  # initialize scaling factor
        self.Tb = nn.Parameter(torch.tensor(0.0))  # initialize bias
    def forward(self, x1, x2, t, inj_act):
        _y = super().forward(x1, x2, t)
        if len(inj_act.shape) == 1:
            inj_act = inj_act.unsqueeze(1) # [N, 1]
        inj_act = inj_act.repeat(1, self.inj_act_dim) # [N, latent_dim]
        inj_act_vec = self.mapping_block(inj_act)
        y_cf = self.out_conv2(_y, inj_act_vec)
        y_cf = self.out_conv3(y_cf)
        t_scaled = self.Ta * t + self.Tb  # scale and bias the time embedding
        y = y_cf * x1 * t_scaled[:,None,None,None,None] * 2.0 / np.log(2) * self.out_scale
        return y
    
    
class ResUNet3D_2EwTwA_CFQuadT(ResUNet3D_2EwT):
    def __init__(self, in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True, out_scale=1.0):
        super().__init__(in_ch, out_ch, depth, init_ch, dropout, use_attn)
        self.out_conv = nn.Identity()
        self.inj_act_dim = init_ch * 4
        self.mapping_block = MappingBlock(self.inj_act_dim, n_layers=4)
        self.out_conv2 = StyleConv3DBlock(self.inj_act_dim, self.init_ch, self.init_ch//2)
        self.out_conv3 = nn.Conv3d(self.init_ch//2, out_ch, kernel_size=1)
        self.out_scale = out_scale  
        self.Ta = nn.Parameter(torch.tensor(0.0))  
        self.Tb = nn.Parameter(torch.tensor(1.0)) 
        self.Tc = nn.Parameter(torch.tensor(0.0)) 
    def forward(self, x1, x2, t, inj_act):
        _y = super().forward(x1, x2, t)
        if len(inj_act.shape) == 1:
            inj_act = inj_act.unsqueeze(1) # [N, 1]
        inj_act = inj_act.repeat(1, self.inj_act_dim) # [N, latent_dim]
        inj_act_vec = self.mapping_block(inj_act)
        y_cf = self.out_conv2(_y, inj_act_vec)
        y_cf = self.out_conv3(y_cf)
        t_scaled = self.Ta * t**2 + self.Tb * t + self.Tc  # quadratic scaling of the time embedding
        y = y_cf * x1 * t_scaled[:,None,None,None,None] * 2.0 / np.log(2) * self.out_scale
        return y
    
    
class ResUNet3D_2EwTwA_LrCFQuadT(ResUNet3D_2EwT):
    def __init__(self, in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True, out_scale=1.0, de_resolution=2):
        super().__init__(in_ch, out_ch, depth, init_ch, dropout, use_attn)
        self.out_conv = nn.Identity()
        self.inj_act_dim = init_ch * 4
        self.mapping_block = MappingBlock(self.inj_act_dim, n_layers=4)
        self.out_conv2 = StyleConv3DBlock(self.inj_act_dim, self.init_ch, self.init_ch//2)
        assert de_resolution == 2 or de_resolution == 4, "de_resolution must be 2 or 4"
        if de_resolution == 2: # 
            self.out_conv3 = nn.Conv3d(self.init_ch//2, out_ch, kernel_size=3, stride=2, padding=1)
        else: # de_resolution == 4
            self.out_conv3 = nn.Sequential(
                nn.Conv3d(self.init_ch//2, self.init_ch//2, kernel_size=3, stride=2, padding=1),
                nn.Conv3d(self.init_ch//2, out_ch, kernel_size=3, stride=2, padding=1)
            )
        self.out_scale = out_scale  
        self.de_resolution = de_resolution
        self.Ta = nn.Parameter(torch.tensor(0.0))  
        self.Tb = nn.Parameter(torch.tensor(1.0)) 
        self.Tc = nn.Parameter(torch.tensor(0.0)) 
    def forward(self, x1, x2, t, inj_act):
        _y = super().forward(x1, x2, t)
        if len(inj_act.shape) == 1:
            inj_act = inj_act.unsqueeze(1) # [N, 1]
        inj_act = inj_act.repeat(1, self.inj_act_dim) # [N, latent_dim]
        inj_act_vec = self.mapping_block(inj_act)
        y_cf = self.out_conv2(_y, inj_act_vec)
        y_cf = self.out_conv3(y_cf)
        y_cf = F.interpolate(y_cf, scale_factor=self.de_resolution, mode='nearest')  # upsample to original resolution
        t_scaled = self.Ta * t**2 + self.Tb * t + self.Tc  # quadratic scaling of the time embedding
        y = y_cf * x1 * t_scaled[:,None,None,None,None] * 2.0 / np.log(2) * self.out_scale
        return y
    
    
class ResUNet3D_2EwTwA_CFCubicT(ResUNet3D_2EwT): # Too complex
    def __init__(self, in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True, out_scale=1.0):
        super().__init__(in_ch, out_ch, depth, init_ch, dropout, use_attn)
        self.out_conv = nn.Identity()
        self.inj_act_dim = init_ch * 4
        self.mapping_block = MappingBlock(self.inj_act_dim, n_layers=4)
        self.out_conv2 = StyleConv3DBlock(self.inj_act_dim, self.init_ch, self.init_ch//2)
        self.out_conv3 = nn.Conv3d(self.init_ch//2, out_ch, kernel_size=1)
        
        self.t_coeff = nn.Sequential(
            nn.Conv3d(self.init_ch, self.init_ch, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(self.init_ch, self.init_ch, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveMaxPool3d(1),
            nn.Flatten(),
            nn.Linear(self.init_ch, self.init_ch//2),  
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.init_ch//2, 4)  # 4 coefficients for cubic polynomial
        )   
             
        self.out_scale = out_scale 
    def forward(self, x1, x2, t, inj_act):
        _y = super().forward(x1, x2, t)
        
        if len(inj_act.shape) == 1:
            inj_act = inj_act.unsqueeze(1) # [N, 1]
        inj_act = inj_act.repeat(1, self.inj_act_dim) # [N, latent_dim]
        inj_act_vec = self.mapping_block(inj_act)
        y_cf = self.out_conv2(_y, inj_act_vec)
        y_cf = self.out_conv3(y_cf) # (B, 4, D, H, W)
        
        t_vec = torch.stack([1e-4 * t**3, 1e-2 * t**2, t, 1e2 * torch.ones_like(t)], dim=1)  # (B, 4)
        _t_coeff = self.t_coeff(_y)  # (B, 4)
        t_scaled = torch.sum(_t_coeff * t_vec, dim=1)  # (B,)
        y = y_cf * x1 * t_scaled[:,None,None,None,None]  * self.out_scale
        return y



class CodebookMapper(nn.Module):
    def __init__(self, num_codes=64, code_dim=16, scale_factor=1, metric="cosine", init_center=0.0, init_magnitude=1e-4):
        """
        Args:
            num_codes (int): Number of codebook entries
            code_dim (int): Dimensionality of feature vectors
            scale_factor (int): Downsampling factor (1, 2, 4, 8, 16)
            soft (bool): Use soft assignment if True (differentiable)
        """
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.scale_factor = scale_factor
        self.metric = metric.lower()
        assert self.metric in ["euclidean", "cosine"], "Metric must be 'euclidean' or 'cosine'"

        # Learnable codebook
        self.keys = nn.Parameter(torch.randn(num_codes, code_dim))   # (K, C)
        self.values = nn.Parameter(init_center + init_magnitude * torch.randn(num_codes))  # (K,)

    def forward(self, x):  # x: (B, C, D, H, W)
        B, C, D, H, W = x.shape
        assert C == self.code_dim, f"Input channels ({C}) must match code_dim ({self.code_dim})"

        # Downsample the input volume if needed
        if self.scale_factor > 1:
            x_down = F.avg_pool3d(x, kernel_size=self.scale_factor, stride=self.scale_factor)  # (B, C, D', H', W')
        else:
            x_down = x

        B, C, Dd, Hd, Wd = x_down.shape
        N = Dd * Hd * Wd

        # Flatten to (B, N, C)
        x_flat = x_down.view(B, C, -1).permute(0, 2, 1)  # (B, N, C)

        if self.metric == "euclidean":
            # Compute distances to codebook keys: (B, N, K)
            x_sq = (x_flat ** 2).sum(dim=2, keepdim=True)        # (B, N, 1)
            k_sq = (self.keys ** 2).sum(dim=1, keepdim=True).t() # (1, K)
            cross = x_flat @ self.keys.t()                       # (B, N, K)
            dists = x_sq + k_sq - 2 * cross                      # (B, N, K)
            weights = F.softmax(-dists, dim=2)                          # (B, N, K)
            idx_hard = torch.argmin(dists, dim=2)  # (B, N)
            
        elif self.metric == "cosine":
            # Normalize input and keys
            x_norm = F.normalize(x_flat, dim=2)
            k_norm = F.normalize(self.keys, dim=1)
            # Compute cosine similarity: (B, N, K)
            similarity = torch.matmul(x_norm, k_norm.t())  # (B, N, K)
            weights = F.softmax(similarity, dim=2)  # (B, N, K)
            idx_hard = torch.argmax(similarity, dim=2)  # (B, N)
            
        # value_map_flat = torch.sum(weights * self.values[None, None, :], dim=2)  # (B, N)
        
        values_soft = torch.sum(weights * self.values[None, None, :], dim=2)
        # Hard value selection (no grad)
        values_hard = self.values[idx_hard]
        # Straight-through trick
        value_map_flat = values_hard + (values_soft - values_hard).detach()

        # Reshape to (B, 1, D', H', W')
        value_map = value_map_flat.view(B, 1, Dd, Hd, Wd)

        # Upsample to original resolution
        if self.scale_factor > 1:
            value_map = F.interpolate(value_map, size=(D, H, W), mode='nearest')

        return value_map

    
class ResUNet3D_2EwTwA_CFCodeT(ResUNet3D_2EwT):
    def __init__(self, in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True, out_scale=1.0, num_codes=32):
        super().__init__(in_ch, out_ch, depth, init_ch, dropout, use_attn)
        self.out_conv = nn.Identity()
        self.inj_act_dim = init_ch * 4
        self.mapping_block = MappingBlock(self.inj_act_dim, n_layers=4)
        self.out_conv2 = StyleConv3DBlock(self.inj_act_dim, self.init_ch, self.init_ch//2)
        self.out_conv3 = nn.Conv3d(self.init_ch//2, out_ch, kernel_size=1)
        
        scale_factor = 4
        
        self.T3_mapping = CodebookMapper(num_codes=num_codes, code_dim=self.init_ch//2, scale_factor=scale_factor, init_center=0.0, init_magnitude=1e-6)
        self.T2_mapping = CodebookMapper(num_codes=num_codes, code_dim=self.init_ch//2, scale_factor=scale_factor, init_center=0.0, init_magnitude=1e-6)
        self.T1_mapping = CodebookMapper(num_codes=num_codes, code_dim=self.init_ch//2, scale_factor=scale_factor, init_center=2.0 / np.log(2), init_magnitude=1e-6)
        self.T0_mapping = CodebookMapper(num_codes=num_codes, code_dim=self.init_ch//2, scale_factor=scale_factor, init_center=0.0, init_magnitude=1e-6)
        
        self.T_conv = nn.Sequential(
            nn.Conv3d(self.init_ch, self.init_ch, kernel_size=1),
            nn.LeakyReLU(0.3, inplace=True),
            nn.Conv3d(self.init_ch, self.init_ch//2, kernel_size=1)
        )   
             
        self.out_scale = out_scale
        
    def forward(self, x1, x2, t, inj_act):
        _y = super().forward(x1, x2, t)
        
        if len(inj_act.shape) == 1:
            inj_act = inj_act.unsqueeze(1) # [N, 1]
        inj_act = inj_act.repeat(1, self.inj_act_dim) # [N, latent_dim]
        inj_act_vec = self.mapping_block(inj_act)
        y_cf = self.out_conv2(_y, inj_act_vec)
        y_cf = self.out_conv3(y_cf) # (B, 4, D, H, W)
        
        t_vec = torch.stack([1e-4 * t**3, 1e-2 * t**2, t, 1e2 * torch.ones_like(t)], dim=1)  # (B, 4)
        yt = self.T_conv(_y)  # (B, C, D, H, W)
        T3 = self.T3_mapping(yt)  # (B, 1, D, H, W)
        T2 = self.T2_mapping(yt)
        T1 = self.T1_mapping(yt)
        T0 = self.T0_mapping(yt)
        T_coeff = torch.cat([T3, T2, T1, T0], dim=1)  # (B, 4, D, H, W)
        t_scaled = torch.sum(T_coeff * t_vec[:,:,None,None,None], dim=1, keepdim=True)  # (B, 1, D, H, W)
        y = y_cf * x1 * t_scaled * self.out_scale
        return y



class ResUNet3D_3EwT(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True):
        super(ResUNet3D_3EwT, self).__init__()
        self.depth = depth
        self.use_attn = use_attn

        temb_ch = init_ch * 4  
        self.temb_ch = temb_ch
        self.init_ch = init_ch
        use_norm = True
        
        self.conv_ins = nn.ModuleList([
            ResnetBlockTt(in_channels=in_ch, out_channels=init_ch, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm),
            ResnetBlockTt(in_channels=in_ch, out_channels=init_ch, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm),
            ResnetBlockTt(in_channels=in_ch, out_channels=init_ch, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm),
        ])
        self.encoder_conv_blocks = nn.ModuleList([
            nn.ModuleList(),
            nn.ModuleList(),
            nn.ModuleList(),
        ])
        self.encoder_down_blocks = nn.ModuleList([
            nn.ModuleList(),
            nn.ModuleList(),
            nn.ModuleList(),
        ])
        
        self.decoder_conv_blocks = nn.ModuleList()
        self.decoder_up_blocks = nn.ModuleList()
        
        # timestep embedding
        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([
            torch.nn.Linear(in_features=init_ch, out_features=temb_ch),
            torch.nn.Linear(in_features=temb_ch, out_features=temb_ch),
        ])

        # Encoder path
        for d in range(depth):
            n_in = init_ch*(2**d)
            n_out = 2 * n_in
            for e in range(3):
                self.encoder_down_blocks[e].append(Downsample(n_in, with_conv=True))
                self.encoder_conv_blocks[e].append(ResnetBlockTt(in_channels=n_in, out_channels=n_out, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm))
            

        n_btnk = init_ch * (2**depth)
        if use_attn == True:
            self.attn_btnk = Attn3DBlock(in_channels=3*n_btnk)
        self.btnk_conv = ResnetBlockTt(in_channels=3*n_btnk, out_channels=n_btnk, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm)
        
        # Decoder path
        for d in range(depth-1, -1, -1):
            n_in = init_ch*(2**(d+1))
            n_out = n_in // 2
            self.decoder_up_blocks.append(Upsample(n_in, with_conv=True, out_channels=n_out))
            self.decoder_conv_blocks.append(ResnetBlockTt(in_channels=4*n_out, out_channels=n_out, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm))
            
        self.out_conv = nn.Conv3d(init_ch, out_ch, kernel_size=1)


    def forward(self, x1, x2, x3, t):
        encoder_outputs = [
            [],
            [],
            [],
        ]
        # timestep embedding
        temb = get_scalar_embedding(t, self.init_ch)  # t: mapping from idx_in_batch to timestep
        # temb (B, ch) (32, 128)
        temb = self.temb.dense[0](temb)
        temb = nonlinearity(temb)
        # temb (B, temb_ch) (32, 512)
        temb = self.temb.dense[1](temb)
        
        # Encoder path
        xs = [x1, x2, x3]
        xs_ = []
        for i in range(3):
            x = self.conv_ins[i](xs[i], temb)
            for d in range(self.depth):
                encoder_outputs[i].append(x)
                x = self.encoder_down_blocks[i][d](x)
                x = self.encoder_conv_blocks[i][d](x, temb)
            xs_.append(x)
        

        # Decoder path
        x = torch.cat(xs_, dim=1)
        if self.use_attn == True:
            x = self.attn_btnk(x)
        x = self.btnk_conv(x, temb)
        
        for i in range(self.depth):
            j = -(i+1)
            x = self.decoder_up_blocks[i](x)
            x = torch.cat([x, encoder_outputs[0][j], encoder_outputs[1][j], encoder_outputs[2][j]], dim=1)
            x = self.decoder_conv_blocks[i](x, temb)

        out = self.out_conv(x)
        
        return out


class ResUNet3D_3EwTwA(ResUNet3D_3EwT):
    def __init__(self, in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True):
        super().__init__(in_ch, out_ch, depth, init_ch, dropout, use_attn)
        self.out_conv = nn.Identity()
        self.inj_act_dim = init_ch * 4
        self.mapping_block = MappingBlock(self.inj_act_dim, n_layers=4)
        self.out_conv2 = StyleConv3DBlock(self.inj_act_dim, self.init_ch, self.init_ch//2)
        self.out_conv3 = nn.Conv3d(self.init_ch//2, out_ch, kernel_size=1)
        
    def forward(self, x1, x2, x3, t, inj_act):
        _y = super().forward(x1, x2, x3, t)
        if len(inj_act.shape) == 1:
            inj_act = inj_act.unsqueeze(1) # [N, 1]
        inj_act = inj_act.repeat(1, self.inj_act_dim) # [N, latent_dim]
        inj_act_vec = self.mapping_block(inj_act)
        y = self.out_conv2(_y, inj_act_vec)
        return self.out_conv3(y)
    
    
class ResUNet3D_3EwTwA_CF(ResUNet3D_3EwT):
    def __init__(self, in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True, out_scale=1.0):
        super().__init__(in_ch, out_ch, depth, init_ch, dropout, use_attn)
        self.out_conv = nn.Identity()
        self.inj_act_dim = init_ch * 4
        self.mapping_block = MappingBlock(self.inj_act_dim, n_layers=4)
        self.out_conv2 = StyleConv3DBlock(self.inj_act_dim, self.init_ch, self.init_ch//2)
        self.out_conv3 = nn.Conv3d(self.init_ch//2, out_ch, kernel_size=1)
        self.out_scale = out_scale
        
    def forward(self, x1, x2, x3, t, inj_act):
        _y = super().forward(x1, x2, x3, t)
        if len(inj_act.shape) == 1:
            inj_act = inj_act.unsqueeze(1) # [N, 1]
        inj_act = inj_act.repeat(1, self.inj_act_dim) # [N, latent_dim]
        inj_act_vec = self.mapping_block(inj_act)
        y_cf = self.out_conv2(_y, inj_act_vec)
        y_cf = self.out_conv3(y_cf)
        y = y_cf * x1 * t[:,None,None,None,None] * 2.0 / np.log(2) * self.out_scale
        return y
        
        
class ResUNet3D_3EwTwA_CFQuadT(ResUNet3D_3EwT):
    def __init__(self, in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True, out_scale=1.0):
        super().__init__(in_ch, out_ch, depth, init_ch, dropout, use_attn)
        self.out_conv = nn.Identity()
        self.inj_act_dim = init_ch * 4
        self.mapping_block = MappingBlock(self.inj_act_dim, n_layers=4)
        self.out_conv2 = StyleConv3DBlock(self.inj_act_dim, self.init_ch, self.init_ch//2)
        self.out_conv3 = nn.Conv3d(self.init_ch//2, out_ch, kernel_size=1)
        self.out_scale = out_scale  
        self.Ta = nn.Parameter(torch.tensor(0.0))  
        self.Tb = nn.Parameter(torch.tensor(1.0)) 
        self.Tc = nn.Parameter(torch.tensor(0.0)) 
    def forward(self, x1, x2, x3, t, inj_act):
        _y = super().forward(x1, x2, x3, t)
        if len(inj_act.shape) == 1:
            inj_act = inj_act.unsqueeze(1) # [N, 1]
        inj_act = inj_act.repeat(1, self.inj_act_dim) # [N, latent_dim]
        inj_act_vec = self.mapping_block(inj_act)
        y_cf = self.out_conv2(_y, inj_act_vec)
        y_cf = self.out_conv3(y_cf)
        t_scaled = self.Ta * t**2 + self.Tb * t + self.Tc  # quadratic scaling of the time embedding
        y = y_cf * x1 * t_scaled[:,None,None,None,None] * 2.0 / np.log(2) * self.out_scale
        return y





class ResUNet3D_4EwT(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True, clinical_feature_num=10, clinical_input_dim=3, clinical_embed_dim=64, num_heads=4, num_layers=2):
        super(ResUNet3D_4EwT, self).__init__()
        self.depth = depth
        self.use_attn = use_attn

        temb_ch = init_ch * 4  
        self.temb_ch = temb_ch
        self.init_ch = init_ch
        use_norm = True
        self.clinical_embed_dim = clinical_embed_dim
        # Input linear projection to embedding dimension
        self.embedding = nn.Linear(clinical_input_dim, clinical_embed_dim)
        _div = 8
        seq_len = _div * (clinical_feature_num // _div + 1)
        # Positional encoding
        self.pos_embedding = nn.Parameter(torch.zeros(1, seq_len, clinical_embed_dim))  # clinical_feature_num = seq_len
        self.clinical_feature_padding = nn.Parameter(torch.zeros(1, seq_len-clinical_feature_num, clinical_embed_dim))
        # Transformer encoder layers
        hidden_dim = 4 * clinical_embed_dim
        encoder_layer = nn.TransformerEncoderLayer(d_model=clinical_embed_dim, nhead=num_heads, dim_feedforward=hidden_dim, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers) # output shape: (batch_size, seq_len, embed_dim) 
        self.fc_agg = nn.Linear(clinical_embed_dim, 1) # output shape: (batch_size, seq_len, 1)
        
        self.conv_ins = nn.ModuleList([
            ResnetBlockTt(in_channels=in_ch, out_channels=init_ch, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm),
            ResnetBlockTt(in_channels=in_ch, out_channels=init_ch, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm),
            ResnetBlockTt(in_channels=in_ch, out_channels=init_ch, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm),
        ])
        self.encoder_conv_blocks = nn.ModuleList([
            nn.ModuleList(),
            nn.ModuleList(),
            nn.ModuleList(),
        ])
        self.encoder_down_blocks = nn.ModuleList([
            nn.ModuleList(),
            nn.ModuleList(),
            nn.ModuleList(),
        ])
        
        self.decoder_conv_blocks = nn.ModuleList()
        self.decoder_up_blocks = nn.ModuleList()
        
        # timestep embedding
        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([
            torch.nn.Linear(in_features=init_ch, out_features=temb_ch),
            torch.nn.Linear(in_features=temb_ch, out_features=temb_ch),
        ])

        # Encoder path
        for d in range(depth):
            n_in = init_ch*(2**d)
            n_out = 2 * n_in
            for e in range(3):
                self.encoder_down_blocks[e].append(Downsample(n_in, with_conv=True))
                self.encoder_conv_blocks[e].append(ResnetBlockTt(in_channels=n_in, out_channels=n_out, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm))
            

        n_btnk = init_ch * (2**depth)
        if use_attn == True:
            self.attn_btnk = Attn3DBlock(in_channels=3*n_btnk+seq_len)
        self.btnk_conv = ResnetBlockTt(in_channels=3*n_btnk+seq_len, out_channels=n_btnk, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm)
        
        # Decoder path
        for d in range(depth-1, -1, -1):
            n_in = init_ch*(2**(d+1))
            n_out = n_in // 2
            self.decoder_up_blocks.append(Upsample(n_in, with_conv=True, out_channels=n_out))
            self.decoder_conv_blocks.append(ResnetBlockTt(in_channels=4*n_out, out_channels=n_out, temb_channels=temb_ch, dropout=dropout, use_norm=use_norm))
            
        self.out_conv = nn.Conv3d(init_ch, out_ch, kernel_size=1)


    def forward(self, x1, x2, x3, x_clinical, t):
        encoder_outputs = [
            [],
            [],
            [],
        ]
  
        # timestep embedding
        temb = get_scalar_embedding(t, self.init_ch)  # t: mapping from idx_in_batch to timestep
        # temb (B, ch) (32, 128)
        temb = self.temb.dense[0](temb)
        temb = nonlinearity(temb)
        # temb (B, temb_ch) (32, 512)
        temb = self.temb.dense[1](temb)
        
        # Encoder path
        xs = [x1, x2, x3]
        xs_ = []
        for i in range(3):
            x = self.conv_ins[i](xs[i], temb)
            for d in range(self.depth):
                encoder_outputs[i].append(x)
                x = self.encoder_down_blocks[i][d](x)
                x = self.encoder_conv_blocks[i][d](x, temb)
            xs_.append(x)
            
        b, _, n1, n2, n3 = xs_[0].shape
        # x_clinical (B, feat_num, clinical_input_dim)
        
        # Linear projection 
        x_clinical = self.embedding(x_clinical) # (B, feat_num, clinical_embed_dim)
        # # Sine-cosine embedding
        # x_clinical_val = x_clinical[..., 0] # (B, feat_num)
        # x_clinical_val = get_scalar_embedding(x_clinical_val, self.clinical_embed_dim-2, scaler=1000) 
        # x_clinical = torch.cat([x_clinical_val, x_clinical[..., 1:]], dim=-1)
        
        x_clinical = torch.cat([x_clinical, self.clinical_feature_padding.repeat(b,1,1)], dim=1)
        x_clinical = x_clinical + self.pos_embedding
        x_clinical = self.transformer_encoder(x_clinical) # (B, seq_len, clinical_embed_dim)
        x_clinical = self.fc_agg(x_clinical).squeeze(-1) # (B, seq_len)
        x_clinical = x_clinical[..., None, None, None].repeat(1,1,n1,n2,n3) # (B, seq_len, n1, n2, n3)
        xs_.append(x_clinical) # append clinical feature to the encoder output
                
        # Decoder path
        x = torch.cat(xs_, dim=1)
        if self.use_attn == True:
            x = self.attn_btnk(x)
        x = self.btnk_conv(x, temb)
        
        for i in range(self.depth):
            j = -(i+1)
            x = self.decoder_up_blocks[i](x)
            x = torch.cat([x, encoder_outputs[0][j], encoder_outputs[1][j], encoder_outputs[2][j]], dim=1)
            x = self.decoder_conv_blocks[i](x, temb)

        out = self.out_conv(x)
        
        return out


class ResUNet3D_4EwTwA(ResUNet3D_4EwT):
    def __init__(self, in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True, clinical_feature_num=10, clinical_input_dim=3, clinical_embed_dim=64, num_heads=4, num_layers=2):
        super().__init__(in_ch, out_ch, depth, init_ch, dropout, use_attn, clinical_feature_num, clinical_input_dim, clinical_embed_dim, num_heads, num_layers)
        self.out_conv = nn.Identity()
        self.inj_act_dim = init_ch * 4
        self.mapping_block = MappingBlock(self.inj_act_dim, n_layers=4)
        self.out_conv2 = StyleConv3DBlock(self.inj_act_dim, self.init_ch, self.init_ch//2)
        self.out_conv3 = nn.Conv3d(self.init_ch//2, out_ch, kernel_size=1)
    
    def forward(self, x1, x2, x3, x_clinical, t, inj_act):
        _y = super().forward(x1, x2, x3, x_clinical, t)
        if len(inj_act.shape) == 1:
            inj_act = inj_act.unsqueeze(1) # [N, 1]
        inj_act = inj_act.repeat(1, self.inj_act_dim) # [N, latent_dim]
        inj_act_vec = self.mapping_block(inj_act)
        y = self.out_conv2(_y, inj_act_vec)
        return self.out_conv3(y)



if __name__ == "__main__":
    # Initialize the model
    # model = UNet3D(in_channels1=1, in_channels2=1, out_channels=1, depth=4, init_features=32)  # Adjust depth as needed
    # model = ResAttnUNet3D(in_ch1=1, in_ch2=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, min_attn_depth=2)
    
    # model = ResUNet3D_3E(in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True)
    # model = UNet3D_3E(in_channels=1, out_channels=1, depth=4, init_features=32)
    # input_tensor = torch.randn(1, 1, 64, 64, 64)
    # output_tensor = model(input_tensor, input_tensor, input_tensor)
    # print(output_tensor.shape)  # Check the output shape
    
    # # Assuming input size is 1x64x64x64
    # model = ResUNet3D_2EwT(in_ch1=1, in_ch2=1, out_ch=1, depth=4, init_ch=32, dropout=0.1)
    # input_tensor = torch.randn(2, 1, 64, 64, 64)
    # output_tensor = model(input_tensor, input_tensor, torch.randn(2))
    # print(output_tensor.shape)  # Check the output shape
    
    # # Assuming input size is 1x64x64x64
    # model = ResUNet3D_2EwT(in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True)
    # input_tensor = torch.randn(1, 1, 64, 64, 64)
    # output_tensor = model(input_tensor, input_tensor, torch.randn(2))
    # print(output_tensor.shape)  # Check the output shape
    
    # input_tensor = torch.randn(1, 1, 128, 128, 176)
    # input_tensor = torch.randn(1, 1, 64, 64, 64)
    # output_tensor = model(input_tensor, input_tensor)
    # print(output_tensor.shape)
    
    # model = ResUNet3D_4EwT(in_ch=1, out_ch=1, depth=4, init_ch=32, dropout=0.1, use_attn=True, clinical_feature_num=10, clinical_input_dim=3, clinical_embed_dim=64, num_heads=4, num_layers=2)
    # input_tensor = torch.randn(1, 1, 64, 64, 64)
    # clinical_tensor = torch.randn(1, 10, 3)
    # output_tensor = model(input_tensor, input_tensor, input_tensor, clinical_tensor, torch.randn(1))
    
    
    
    model = BaseUNet3D(in_channels=1, out_channels=1, depth=4, init_features=32)
    input_tensor = torch.randn(1, 1, 32, 32, 32)
    output_tensor = model(input_tensor)
    print(output_tensor.shape)  # Check the output shape
    
    num_params = count_parameters(model)
    print("Number of parameters:", num_params)
    
    # # Test the scalar embedding function
    # x = torch.arange(0, 1)
    # print(x.shape)
    # y = get_scalar_embedding(x, 16)
    # print(y.shape)