import os
import torch
import nibabel as nib
import numpy as np
import glob
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity



def compute_rmse(array_pred, array_target, mask=None):
    if mask is not None:
        return np.sqrt(np.mean((array_pred[mask] - array_target[mask])**2))
    else:
        return np.sqrt(np.mean((array_pred - array_target)**2))
    
def compute_nrmse(pred, real, mask=None):
    if mask is not None:
        mse = np.mean(np.square(real[mask] - pred[mask]))
        nrmse = np.sqrt(mse) / (np.max(real[mask])-np.min(real[mask]))
    else:
        mse = np.mean(np.square(real - pred))
        nrmse = np.sqrt(mse) / (np.max(real)-np.min(real))
    return nrmse

def compute_mape(array_pred, array_target, mask=None):
    if mask is not None:
        return np.mean(np.abs(array_pred[mask] - array_target[mask]) / (array_target[mask] + 1e-6))
    else:
        return np.mean(np.abs(array_pred - array_target) / (array_target + 1e-6))

def compute_mae(array_pred, array_target, mask=None):
    if mask is not None:
        return np.mean(np.abs(array_pred[mask] - array_target[mask]))
    else:
        return np.mean(np.abs(array_pred - array_target))

def compute_mpe(array_pred, array_target, mask=None):
    if mask is not None:
        return np.mean((array_pred[mask] - array_target[mask]) / (array_target[mask] + 1e-6))
    else:
        return np.mean((array_pred - array_target) / (array_target + 1e-6))

def compute_ssim(pred, real):
    ssim = structural_similarity(real/ float(np.max(real)), pred/ float(np.max(pred)), data_range=1.)
    return ssim


class Evaluator():
    def __init__(self) -> None:
        pass
    
    def read_nifti(self, nifti_path, scaling_factor=1.0):
        nifti = nib.load(nifti_path)
        return nifti.get_fdata() * scaling_factor
    
    def compute_voxel_wise_metrics(self, array_pred, array_target, mask=None):
        rmse = compute_rmse(array_pred, array_target)
        nrmse = compute_nrmse(array_pred, array_target)
        ssim = compute_ssim(array_pred, array_target)
        mape = compute_mape(array_pred, array_target, mask)
        mae = compute_mae(array_pred, array_target, mask)
        mpe = compute_mpe(array_pred, array_target, mask)
        return {"RMSE": rmse, "NRMSE": nrmse, "SSIM": ssim, "MAPE": mape, "MAE": mae, "MPE": mpe}
    
    def compute_organ_wise_metrics(self, array_pred, array_target, organ_mask):
        # print("target shape: ", array_target.shape, "mask shape: ", organ_mask.shape)
        organ_pred = array_pred[organ_mask]
        organ_target = array_target[organ_mask]
        organ_pred_mean = np.mean(organ_pred)
        organ_target_mean = np.mean(organ_target)
        # organ_pred_max = np.max(organ_pred)
        # organ_target_max = np.max(organ_target)
        rmse = compute_rmse(organ_pred, organ_target)
        nrmse = compute_nrmse(organ_pred, organ_target)
        ssim = 0.0 # ignore ssim for organ-wise evaluation
        mpe = compute_mpe(organ_pred_mean, organ_target_mean)
        mape = compute_mape(organ_pred_mean, organ_target_mean)
        mae = compute_mae(organ_pred_mean, organ_target_mean)
        return {"RMSE": rmse, "NRMSE": nrmse, "SSIM": ssim, "MAPE": mape, "MAE": mae, "MPE": mpe, }
                # "dose_pred_mean": organ_pred_mean, "dose_target_mean": organ_target_mean,
                # "dose_pred_max": organ_pred_max, "dose_target_max": organ_target_max}
        
        
