import os
import torch
import numpy as np
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import torchmetrics

class DoseMapTrainer():
    def __init__(self, 
                device,
                train_dataset,
                validation_dataset,
                model,
                loss_func,
                learning_rate,
                batch_size,
                output_path,
                data_use_ratio=1.0,
                num_workers=0) -> None:
        
        self.device = device
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.model = model
        self.data_ratio = data_use_ratio # Use a fraction of the data
        if data_use_ratio < 1.0: 
            self.train_dataset = torch.utils.data.Subset(train_dataset, indices=list(range(int(data_use_ratio*len(train_dataset)))))
            self.validation_dataset = torch.utils.data.Subset(validation_dataset, indices=list(range(int(data_use_ratio*len(validation_dataset)))))
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.9, patience=10, min_lr=1e-5) # for SPECT-based
        # Shuffle is False because we are already shuffling the data in the dataset
        self.num_workers = num_workers
        self.prefetch_factor = 2 if num_workers > 0 else None
        self.train_loader = DataLoader(self.train_dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=self.num_workers, prefetch_factor=self.prefetch_factor) 
        self.validation_loader = DataLoader(self.validation_dataset, batch_size=1, shuffle=False, drop_last=False, num_workers=self.num_workers, prefetch_factor=self.prefetch_factor)
        self.num_batch_train = len(self.train_loader)
        self.num_batch_validation = len(self.validation_loader)
        self.loss_func = loss_func
        self.output_path = output_path
        os.makedirs(output_path, exist_ok=True)
        self.log_dir = os.path.join(output_path, "logs")
        self.writer = SummaryWriter(self.log_dir)
        self.model_weights_path = os.path.join(output_path, "weights")
        os.makedirs(self.model_weights_path, exist_ok=True)
        
        print("Number of samples in training dataset: ", len(self.train_dataset))
        print("Number of samples in validation dataset: ", len(self.validation_dataset))
        
        self.num_batch_compute_avg_loss = 5

        self.mse_metric = torchmetrics.MeanSquaredError().cuda()
        self.mae_metric = torchmetrics.MeanAbsoluteError().cuda()
        
        
        
    def prepare_input(self, batch):
        x_pet = batch["PET"].to(self.device)
        x_dm = batch["input_MTPD"].to(self.device)
        return [x_pet, x_dm]
    
        
    def run_batch(self, batch, train=True, grad_clip_norm=None):
        # {"PET": pet_patch, "input_MTPD": input_mtpd_patch, "target_MTPD": target_mtpd_patch}
        xs = self.prepare_input(batch)
        y_dm = batch["target_MTPD"].to(self.device)
        y_pred = self.model(*xs)
        loss = self.loss_func(y_pred, y_dm)
        if train:
            self.optimizer.zero_grad()
            loss.backward()
            if bool(grad_clip_norm):
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=grad_clip_norm)
            self.optimizer.step()
        
        self.mae_metric.update(y_pred, y_dm)
        self.mse_metric.update(y_pred, y_dm)
        return loss.item()

    
    def validation_at_epoch_end(self, epoch):
        self.model.eval()
        self.mae_metric.reset()
        self.mse_metric.reset()
        # Initialize evaluation metrics
        accum_val_loss = 0.0
        batch_size = self.validation_loader.batch_size
        with torch.no_grad():
            with tqdm(total=self.num_batch_validation, desc=f"Epoch {epoch}/{self.num_epochs}", unit=f"B{batch_size}") as pbar:
                for batch_idx, batch in enumerate(self.validation_loader):
                    loss_value = self.run_batch(batch, train=False)
                    accum_val_loss += loss_value
                    if batch_idx % self.num_batch_compute_avg_loss == 0:
                        pbar.set_postfix({'Loss': accum_val_loss/(batch_idx+1)})
                    pbar.update(1)
            accum_val_loss /= self.num_batch_validation
            valid_mae = self.mae_metric.compute()
            valid_mse = self.mse_metric.compute()
            self.writer.add_scalar('Loss/validation', accum_val_loss, epoch)
            self.writer.add_scalar('MAE/validation', valid_mae, epoch)
            self.writer.add_scalar('MSE/validation', valid_mse, epoch)
            print(f"Epoch {epoch}, Validation Loss: {accum_val_loss}, MAE: {valid_mae}, MSE: {valid_mse}")
        return accum_val_loss
    
    
    def train(self, num_epochs=100, start_epoch=1, model_weights_path=None, save_only_the_best=False, grad_clip_norm=None, n_early_stop=-1):
        val_loss_list = []
        best_val_loss = float('inf')
        prev_weights_path = None
        self.num_epochs = num_epochs
        if model_weights_path:
            self.model.load_state_dict(torch.load(model_weights_path))
            print(f"Loaded model weights from {model_weights_path}")
        
        batch_size = self.train_loader.batch_size
        for epoch in range(start_epoch, num_epochs+1):
            self.model.train()
            accum_train_loss = 0.0
            self.mae_metric.reset()
            self.mse_metric.reset()
            with tqdm(total=self.num_batch_train, desc=f"Epoch {epoch}/{num_epochs}", unit=f"B{batch_size}") as pbar:
                for batch_idx, batch in enumerate(self.train_loader):
                    loss_value = self.run_batch(batch, train=True, grad_clip_norm=grad_clip_norm)
                    accum_train_loss += loss_value
                    if batch_idx % self.num_batch_compute_avg_loss == 0:
                        pbar.set_postfix({'Loss': accum_train_loss/(batch_idx+1)})
                    pbar.update(1)
                
            accum_train_loss /= self.num_batch_train
            train_mae = self.mae_metric.compute()
            train_mse = self.mse_metric.compute()
            self.writer.add_scalar('Loss/train', accum_train_loss, epoch)
            self.writer.add_scalar('MAE/train', train_mae, epoch)
            self.writer.add_scalar('MSE/train', train_mse, epoch)
            print(f"Epoch {epoch}, Train Loss: {accum_train_loss}, MAE: {train_mae}, MSE: {train_mse}")
            
            val_loss = self.validation_at_epoch_end(epoch)
            self.scheduler.step(val_loss)
            val_loss_list.append(val_loss)
            
            if not save_only_the_best:    
                # save model each epoch
                torch.save(self.model.state_dict(), os.path.join(self.model_weights_path, f"model_epoch_{epoch:03d}.pth"))
            else:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    _model_weights_path = os.path.join(self.model_weights_path, f"model_epoch_{epoch:03d}.pth")
                    torch.save(self.model.state_dict(), _model_weights_path)
                    print(f"Saved model weights to {_model_weights_path}")
                    if bool(prev_weights_path):
                        os.remove(prev_weights_path)
                    prev_weights_path = _model_weights_path
            
            if n_early_stop > 0:
                if len(val_loss_list) > n_early_stop:
                    if all([val_loss_list[-1] > val_loss_list[-i] for i in range(2, n_early_stop+2)]):
                        print(f"Early stopping at epoch {epoch}")
                        break
            

    
class SPECTDoseMapTrainer(DoseMapTrainer): # patch-based model trainer
    def __init__(self, device, train_dataset, validation_dataset, model, loss_func, learning_rate, batch_size, output_path, data_use_ratio=1, num_workers=0) -> None:
        super().__init__(device, train_dataset, validation_dataset, model, loss_func, learning_rate, batch_size, output_path, data_use_ratio, num_workers)
    def prepare_input(self, batch):
        x1 = batch["SPECT"].to(self.device)
        x2 = batch["PET"].to(self.device)
        t = batch["acquisition_time"].to(self.device)
        return [x1, x2, t]
    
         
    
class LowResolutionSPECTDoseMapTrainer(DoseMapTrainer):
    def __init__(self, device, train_dataset, validation_dataset, model, loss_func, learning_rate, batch_size, output_path, data_use_ratio=1, num_workers=0) -> None:
        super().__init__(device, train_dataset, validation_dataset, model, loss_func, learning_rate, batch_size, output_path, data_use_ratio, num_workers)
    def prepare_input(self, batch):
        x_spect = batch["SPECT"].to(self.device)
        x_ct = batch["CT"].to(self.device)
        t = batch["acquisition_time"].to(self.device)
        return [x_spect, x_ct, t]



class LowResolutionSPECTDoseMapTrainerWithInjAct(DoseMapTrainer):
    def __init__(self, device, train_dataset, validation_dataset, model, loss_func, learning_rate, batch_size, output_path, data_use_ratio=1, num_workers=0) -> None:
        super().__init__(device, train_dataset, validation_dataset, model, loss_func, learning_rate, batch_size, output_path, data_use_ratio, num_workers)
    def prepare_input(self, batch):
        x_spect = batch["SPECT"].to(self.device)
        x_ct = batch["CT"].to(self.device)
        t = batch["acquisition_time"].to(self.device)
        inj_act = batch["RadionuclideTotalDose"].to(self.device)
        return [x_spect, x_ct, t, inj_act]
    


class LowResolutionSPECTDoseMapTrainerWithInjAct_Decomp(DoseMapTrainer):
    def __init__(self, device, train_dataset, validation_dataset, model, loss_func, learning_rate, batch_size, output_path, data_use_ratio=1, num_workers=0,
                 out_scale=1.0) -> None:
        super().__init__(device, train_dataset, validation_dataset, model, loss_func, learning_rate, batch_size, output_path, data_use_ratio, num_workers)
        self.out_scale = out_scale
    def prepare_input(self, batch):
        x_spect = batch["SPECT"].to(self.device)
        x_ct = batch["CT"].to(self.device)
        t = batch["acquisition_time"].to(self.device)
        inj_act = batch["RadionuclideTotalDose"].to(self.device)
        return [x_spect, x_ct, t, inj_act]
    def run_batch(self, batch, train=True, grad_clip_norm=None):
        xs = self.prepare_input(batch)
        y_dm = batch["target_MTPD"].to(self.device)
        y_dm_cf = batch["target_MTPD_CF"].to(self.device)
        y_pred_cf = self.model(*xs)
        loss = self.loss_func(y_pred_cf, y_dm_cf)
        if train:
            self.optimizer.zero_grad()
            loss.backward()
            if bool(grad_clip_norm):
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=grad_clip_norm)
            self.optimizer.step()
        
        x1 = xs[0]  # SPECT
        t = xs[2]  # acquisition time
        y_pred_cf = torch.clamp(y_pred_cf, min=0.0, max=10.0)  # Ensure no negative values
        y_pred = y_pred_cf * x1 * t[:,None,None,None,None] * 2.0 / np.log(2) * self.out_scale
        self.mae_metric.update(y_pred, y_dm)
        self.mse_metric.update(y_pred, y_dm)
        return loss.item()
    


class LowResolutionSPECTDoseMapTrainer3e(DoseMapTrainer):
    def __init__(self, device, train_dataset, validation_dataset, model, loss_func, learning_rate, batch_size, output_path, data_use_ratio=1, num_workers=0) -> None:
        super().__init__(device, train_dataset, validation_dataset, model, loss_func, learning_rate, batch_size, output_path, data_use_ratio, num_workers)
    def prepare_input(self, batch):
        x_spect = batch["SPECT"].to(self.device)
        x_pet = batch["PET"].to(self.device)
        x_ct = batch["CT"].to(self.device)
        t = batch["acquisition_time"].to(self.device)
        return [x_spect, x_ct, x_pet, t]
    
 
    
class LowResolutionSPECTDoseMapTrainer3eWithInjAct(DoseMapTrainer):
    def __init__(self, device, train_dataset, validation_dataset, model, loss_func, learning_rate, batch_size, output_path, data_use_ratio=1, num_workers=0) -> None:
        super().__init__(device, train_dataset, validation_dataset, model, loss_func, learning_rate, batch_size, output_path, data_use_ratio, num_workers)
    def prepare_input(self, batch):
        x_spect = batch["SPECT"].to(self.device)
        x_pet = batch["PET"].to(self.device)
        x_ct = batch["CT"].to(self.device)
        t = batch["acquisition_time"].to(self.device)
        inj_act = batch["RadionuclideTotalDose"].to(self.device)
        return [x_spect, x_ct, x_pet, t, inj_act]


 
class LowResolutionSPECTDoseMapTrainer4eWithInjAct(DoseMapTrainer):
    def __init__(self, device, train_dataset, validation_dataset, model, loss_func, learning_rate, batch_size, output_path, data_use_ratio=1, num_workers=0) -> None:
        super().__init__(device, train_dataset, validation_dataset, model, loss_func, learning_rate, batch_size, output_path, data_use_ratio, num_workers)
    def prepare_input(self, batch):
        x_spect = batch["SPECT"].to(self.device)
        x_pet = batch["PET"].to(self.device)
        x_ct = batch["CT"].to(self.device)
        x_clinical = batch["ClinicalFeatures"].to(self.device)
        t = batch["acquisition_time"].to(self.device)
        inj_act = batch["RadionuclideTotalDose"].to(self.device)
        return [x_spect, x_ct, x_pet, x_clinical, t, inj_act]