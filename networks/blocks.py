import torch
import torch.nn as nn
import math
import torch.nn.functional as F


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_scalar_embedding(scalar_values, embedding_dim, scaler=10000):
    l = len(scalar_values.shape)
    half_dim = embedding_dim // 2
    emb = math.log(scaler) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb)
    emb = emb.to(device=scalar_values.device)
    if l == 1:
        emb = scalar_values.float()[:, None] * emb[None, :]
    elif l == 2:
        emb = scalar_values.float()[:, :, None] * emb[None, None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    return emb



# def nonlinearity(x):
#     # swish
#     return x * torch.sigmoid(x)

def nonlinearity(x):
    # leaky relu
    return nn.functional.leaky_relu(x, negative_slope=0.3)


def Normalize(in_channels):
    return torch.nn.GroupNorm(num_groups=8, num_channels=in_channels, eps=1e-6, affine=True)


class MLP(nn.Module):
    def __init__(self, num_channels=[128, 64, 32, 1]):
        super(MLP, self).__init__()
        self.layers = nn.ModuleList()
        for i in range(len(num_channels)-1):
            self.layers.append(nn.Linear(num_channels[i], num_channels[i+1]))
            if i < len(num_channels)-2:
                self.layers.append(nn.LeakyReLU(negative_slope=0.1, inplace=True))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    
    
    
    
class ResnetBlock(nn.Module):
    def __init__(self, *, in_channels, out_channels=None, conv_shortcut=False,
                 dropout, use_norm=True):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.use_norm = use_norm
        self.conv1 = torch.nn.Conv3d(in_channels,
                                     out_channels,
                                     kernel_size=3,
                                     stride=1,
                                     padding=1)
        if self.use_norm:
            self.norm1 = Normalize(out_channels)
        
        self.dropout = torch.nn.Dropout(dropout)
        self.conv2 = torch.nn.Conv3d(out_channels,
                                     out_channels,
                                     kernel_size=3,
                                     stride=1,
                                     padding=1)
        if self.use_norm:
            self.norm2 = Normalize(out_channels)
        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = torch.nn.Conv3d(in_channels,
                                                     out_channels,
                                                     kernel_size=3,
                                                     stride=1,
                                                     padding=1)
            else:
                self.nin_shortcut = torch.nn.Conv3d(in_channels,
                                                    out_channels,
                                                    kernel_size=1,
                                                    stride=1,
                                                    padding=0)

    def forward(self, x):
        h = x

        h = self.conv1(h)
        if self.use_norm:
            h = self.norm1(h)
        h = nonlinearity(h)

        h = self.dropout(h)
        
        h = self.conv2(h)
        if self.use_norm:
            h = self.norm2(h)
        h = nonlinearity(h)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)

        return x+h




class Attn3DBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels
        self.compress_factor = 1

        self.norm = Normalize(in_channels)
        self.q = torch.nn.Conv3d(in_channels,
                                 in_channels//self.compress_factor,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.k = torch.nn.Conv3d(in_channels,
                                 in_channels//self.compress_factor,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.v = torch.nn.Conv3d(in_channels,
                                 in_channels//self.compress_factor,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.proj_out = torch.nn.Conv3d(in_channels//self.compress_factor,
                                        in_channels,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0)


    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        # compute attention
        b,c,h,w,d = q.shape
        q = q.reshape(b,c,h*w*d)
        q = q.permute(0,2,1)   # b,hwd,c
        k = k.reshape(b,c,h*w*d) # b,c,hwd
        w_ = torch.bmm(q,k)     # b,hwd,hwd    w[b,i,j]=sum_c q[b,i,c]k[b,c,j] 
        w_ = w_ * (int(c)**(-0.5))
        w_ = torch.nn.functional.softmax(w_, dim=2)

        # attend to values
        v = v.reshape(b,c,h*w*d) # b,c,hwd
        w_ = w_.permute(0,2,1)   # b,hwd,hwd (first hwd of k, second of q)
        h_ = torch.bmm(v,w_)     # b, c, hwd (hwd of q) h_[b,c,j] = sum_i v[b,c,i] w_[b,i,j]
        h_ = h_.reshape(b,c,h,w,d)

        h_ = self.proj_out(h_)

        return x+h_




class Upsample(nn.Module):
    def __init__(self, in_channels, with_conv, out_channels=None):
        super().__init__()
        self.with_conv = with_conv
        if self.with_conv:
            self.conv = torch.nn.Conv3d(in_channels,
                                        out_channels,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0)

    def forward(self, x):
        x = torch.nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")
        if self.with_conv:
            x = self.conv(x)
        return x



class Downsample(nn.Module):
    def __init__(self, in_channels, with_conv):
        super().__init__()
        self.with_conv = with_conv
        if self.with_conv:
            # no asymmetric padding in torch conv, must do it ourselves
            self.conv = torch.nn.Conv3d(in_channels,
                                        in_channels,
                                        kernel_size=3,
                                        stride=2,
                                        padding=1)

    def forward(self, x):
        if self.with_conv:
            # pad = (0,1,0,1,0,1)
            # x = torch.nn.functional.pad(x, pad, mode="constant", value=0)
            x = self.conv(x)
        else:
            x = torch.nn.functional.avg_pool2d(x, kernel_size=2, stride=2)
        return x




class ResnetBlockTt(nn.Module):
    def __init__(self, *, in_channels, out_channels=None, conv_shortcut=False,
                 dropout, temb_channels=512, use_norm=True):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.conv1 = torch.nn.Conv3d(in_channels,
                                     out_channels,
                                     kernel_size=3,
                                     stride=1,
                                     padding=1)
        self.use_norm = use_norm
        if self.use_norm:
            self.norm1 = Normalize(out_channels)
        self.temb_proj = torch.nn.Linear(temb_channels,
                                         out_channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.conv2 = torch.nn.Conv3d(out_channels,
                                     out_channels,
                                     kernel_size=3,
                                     stride=1,
                                     padding=1)
        if self.use_norm:
            self.norm2 = Normalize(out_channels)
        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = torch.nn.Conv3d(in_channels,
                                                     out_channels,
                                                     kernel_size=3,
                                                     stride=1,
                                                     padding=1)
            else:
                self.nin_shortcut = torch.nn.Conv3d(in_channels,
                                                    out_channels,
                                                    kernel_size=1,
                                                    stride=1,
                                                    padding=0)

    def forward(self, x, temb):
        h = x
        h = self.conv1(h)
        if self.use_norm:
            h = self.norm1(h)
        h = nonlinearity(h)

        h = h + self.temb_proj(nonlinearity(temb))[:,:,None,None,None]

        h = self.dropout(h)
        
        h = self.conv2(h)
        if self.use_norm:
            h = self.norm2(h)
        h = nonlinearity(h)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)

        return x+h



class MappingBlock(nn.Module):
    def __init__(self, latent_dim, n_layers=4):
        super().__init__()
        self.mapping = nn.Sequential(
            *[nn.Sequential(
                nn.Linear(latent_dim, latent_dim),
                nn.LeakyReLU(0.2, inplace=True),
            ) for _ in range(n_layers)]
        )
    
    def forward(self, x):
        return self.mapping(x)


class Conv3DMod(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, demodulate=True, stride=1, dilation=1):
        super().__init__()
        self.out_channels = out_channels
        self.demodulate = demodulate
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.weight = nn.Parameter(torch.randn((out_channels, in_channels, kernel_size, kernel_size, kernel_size)))
        nn.init.kaiming_normal_(self.weight, a=0, mode='fan_in', nonlinearity='leaky_relu')

    def _get_same_padding(self, size, kernel_size, dilation, stride):
        return ((size - 1) * (stride - 1) + dilation * (kernel_size - 1)) // 2

    def forward(self, x, s): 
        batch, in_channels, kd, kh, kw = x.shape # NIDHW
        w = self.weight.to(x.dtype) # [OIkkk]
        # Pre-normalize inputs.
        if self.demodulate:
            w = w * w.square().mean([1,2,3,4], keepdim=True).rsqrt()
            s = s * s.square().mean().rsqrt()
        # Modulate weights.
        w = w.unsqueeze(0) # [NOIkkk]
        w = w * s[:, None, :, None, None, None] # [NOIkkk]
        # Demodulate weights.
        if self.demodulate:
            dcoefs = (w.square().sum(dim=[2,3,4,5]) + 1e-8).rsqrt() # [NO]
            w = w * dcoefs[:, :, None, None, None, None] # [NOIkkk]
        x = x.reshape(1, -1, kd, kh, kw) # [1, N*I, D, H, W]
        w = w.reshape(-1, in_channels, self.kernel_size, self.kernel_size, self.kernel_size) # [N*O, I, D, H, W]
        padding = self._get_same_padding(kh, self.kernel_size, self.dilation, self.stride)
        x = F.conv3d(x, w, padding=padding, groups=batch) # [N*O, D, H, W]
        x = x.reshape(-1, self.out_channels, kd, kh, kw) # [N, O, D, H, W]
        return x



class StyleConv3DBlock(nn.Module):
    def __init__(self, latent_dim, in_channels, out_channels):
        super().__init__()
        self.to_style1 = nn.Linear(latent_dim, in_channels)
        self.conv1 = Conv3DMod(in_channels, out_channels, kernel_size=3, demodulate=True, stride=1)
        self.to_style2 = nn.Linear(latent_dim, out_channels)
        self.conv2 = Conv3DMod(out_channels, out_channels, kernel_size=3, demodulate=True, stride=1)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        
    def forward(self, x, style_vecs): # style_vecs: [N, latent_dim]
        style1 = self.to_style1(style_vecs)
        x = self.conv1(x, style1)
        x = self.act(x)
        style2 = self.to_style2(style_vecs)
        x = self.conv2(x, style2)
        x = self.act(x)
        return x


