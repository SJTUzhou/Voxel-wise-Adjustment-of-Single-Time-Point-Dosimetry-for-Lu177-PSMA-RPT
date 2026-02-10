import os
import torch
import nibabel as nib
import numpy as np
from scipy.ndimage import zoom
import itertools


def post_process_dose_map(volume):
    """
    DoseMap de-normalization: Currently we apply no normalization to the dose map (Gy/GBq).
    Therefore, we just clip the dose map to 0 and its maximum value.
    """
    return np.clip(volume, 0, np.inf)


def resample_3D_image(array_3d, current_voxel_size, target_voxel_size):
    # Calculate the new shape based on the new voxel size
    current_shape = array_3d.shape
    target_shape = np.round(
        np.array(current_shape) * np.array(current_voxel_size) / np.array(target_voxel_size)).astype(int)
    # Calculate the zoom factors for resampling
    zoom_factors = np.array(target_shape) / np.array(current_shape)
    # Resample the image data
    resampled_data = zoom(array_3d, zoom_factors, order=3)  # Using order=1 for linear interpolation
    return resampled_data, zoom_factors


def pad_to_multiple_of_16(array):
    original_shape = np.array(array.shape)
    new_shape = np.ceil(original_shape / 16).astype(int) * 16
    pad_width = ((0, new_shape[0] - original_shape[0]),
                    (0, new_shape[1] - original_shape[1]),
                    (0, new_shape[2] - original_shape[2]))
    padded_array = np.pad(array, pad_width, mode='constant', constant_values=0)
    return padded_array, pad_width


def crop_to_original_shape(padded_array, pad_width, original_shape):
    slices = tuple(slice(pad_width[i][0], pad_width[i][0] + original_shape[i]) for i in range(3))
    cropped_array = padded_array[slices]
    return cropped_array












class DoseMapPredictor():
    def __init__(self, model:torch.nn.Module, model_weight_path:str, prediction_method:str='from_small_patch', input_voxel_size=(1.65, 1.65, 1.65), patch_size:int=64,
                 device:str="cpu", stride=16, use_CT=True):
        self.patch_size = patch_size
        self.stride = stride
        self.device = torch.device(device)
        self.model_path = model_weight_path
        
        self.generator: torch.nn.Module = model
        self.generator.eval()
        self.generator.to(device)
        if bool(self.model_path):
            self.generator.load_state_dict(torch.load(self.model_path, map_location=device))

        self.group_PET_SUV_mean = 0.373  # model trained with Munich PET DoseMap data
        self.group_PET_SUV_max = 0.1 * 78.625  #  model trained with Munich PET DoseMap data
        self.input_voxel_size = input_voxel_size  # model trained with this voxel size
        self.use_CT = use_CT
        self.method = prediction_method
        assert self.method in ['from_small_patch',
                               'from_whole_volume'], "Invalid method. Choose from_small_patch and from_whole_volume"


    def normalize_PET_image(self, PET, normalization='suv-mean'):
        if normalization == 'suv-mean':
            x = PET / self.group_PET_SUV_mean
        elif normalization == 'suv-max':
            x = PET / self.group_PET_SUV_max
        elif normalization == 'individual-min-max':
            x = (PET - np.min(PET)) / (np.max(PET) - np.min(PET))
        elif normalization == 'log-scale':
            x = np.log1p(PET) / 10.0
        else:
            raise ValueError("Invalid normalization method. Use suv-mean, suv-max, individual-min-max")
        return x
    
    
    def load_and_minmax_normalize_array(self, nii_path, default_shape):
        if not bool(nii_path) or not os.path.exists(nii_path):
            return np.zeros(default_shape, np.float32)
        input_nii = nib.load(nii_path)
        array_input = np.array(input_nii.get_fdata(), np.float32)
        array_input, _ = resample_3D_image(array_input, input_nii.header.get_zooms()[:3], self.input_voxel_size)
        array_input = (array_input - np.min(array_input)) / (np.max(array_input) - np.min(array_input))
        return array_input


    def predict_from_nifti(self, PET_path, input_CT_path, input_dose_map_path, out_dose_map_path, is_PET_SUV=True, normalization='suv-max',
                              patient_weight_kg=70, pretherapy_injected_activity_MBq=130, injected_activity_GBq=None, use_dose_map=True):
        """
        Generate dose map from PET image.
        :param is_PET_SUV: True if the input PET image is in SUV unit (g/ml), False if it is in (Bq/ml).
        :param normalization: Normalization method for the input PET image. Choose from 'suv-mean', 'suv-max', 'individual-min-max'.
        :param output_nifti_filename: Output dose map filename.
        :param patient_weight: Patient weight in kg. Default is 70 kg.
        :param pretherapy_injected_activity: Pretherapy injected activity in MBq. Default is 130 MBq for Munich Ga68 data.
        :return: Path of the generated dose map.
        """

        PET_nii = nib.load(PET_path)
        header = PET_nii.header
        affine = PET_nii.affine
        array_PET_init = np.array(PET_nii.get_fdata(), np.float32)
        current_voxel_size = header.get_zooms()[:3]
        array_PET, zoom_factors = resample_3D_image(array_PET_init, current_voxel_size, self.input_voxel_size)
        if not is_PET_SUV:
            array_PET = array_PET * 1e-3 / pretherapy_injected_activity_MBq * patient_weight_kg  # SUV(g/ml) = kBq/ml / injected_activity_MBq * patient_weight_kg
        array_PET = self.normalize_PET_image(array_PET, normalization)

        imgs_input = [array_PET,]
        if self.use_CT:
            array_input_CT = self.load_and_minmax_normalize_array(input_CT_path, default_shape=array_PET.shape) # Normalize CT to 0-1
            imgs_input.append(array_input_CT)
            assert array_input_CT.shape == array_PET.shape, f"Input PET image and input CT have different shapes: {array_input_CT.shape} vs {array_PET.shape}"
        if use_dose_map:
            array_input_DM = self.load_and_minmax_normalize_array(input_dose_map_path, default_shape=array_PET.shape) # Normalize dose map to 0-1
            imgs_input.append(array_input_DM)
            assert array_input_DM.shape == array_PET.shape, f"Input PET image and input dose have different shapes: {array_input_DM.shape} vs {array_PET.shape}"
        
        if self.method == 'from_whole_volume':
            volume = self.from_whole_volume(imgs_input, t=None, injected_activity_GBq=injected_activity_GBq)
        elif self.method == 'from_small_patch':
            volume = self.from_small_patch(imgs_input, t=None, injected_activity_GBq=injected_activity_GBq)
        else:
            raise ValueError("Invalid method. Choose from_small_patch and from_whole_volume")

        out_dose_map = post_process_dose_map(volume)
        # rescale the dose map to the original PET image size
        out_dose_map = zoom(out_dose_map, 1. / zoom_factors, order=1)
        assert out_dose_map.shape == array_PET_init.shape, f"Dose map shape {out_dose_map.shape} does not match the input PET image shape {array_PET_init.shape}."
        nib.save(nib.Nifti1Image(out_dose_map, affine), out_dose_map_path)
        return out_dose_map_path


    def __img_to_batched_tensor(self, img):
        img_tensor = torch.from_numpy(img).float()
        img_tensor = img_tensor.unsqueeze(0)
        img_tensor = img_tensor.to(self.device)
        return img_tensor
    
    
    def from_whole_volume(self, imgs, t=None, injected_activity_GBq=None, clinical_features=None):
        """
        Apply generator model to whole volume.
        :return: dose map in the unit of Gy/GBq, same resolution as the input resampled image
        """
        img1 = imgs[0]
        original_shape = img1.shape
        img1, pad_width = pad_to_multiple_of_16(img1)
        img1 = img1[np.newaxis, ...]
        img1 = self.__img_to_batched_tensor(img1)
        
        imgs_tensors = [img1,]
        for img in imgs[1:]:
            img, _ = pad_to_multiple_of_16(img)
            img = img[np.newaxis, ...]
            img = self.__img_to_batched_tensor(img)
            imgs_tensors.append(img)
        
        inputs = imgs_tensors
        if clinical_features is not None: # with clinical features
            clinical_features = torch.from_numpy(clinical_features[np.newaxis,...]).float().to(self.device)
            inputs.append(clinical_features)
        if t is not None: # with time information
            t = torch.from_numpy(np.array([t])).float().to(self.device)
            inputs.append(t)
        if injected_activity_GBq is not None: # with injected activity information
            injected_activity_GBq = torch.from_numpy(np.array([injected_activity_GBq])).float().to(self.device)
            inputs.append(injected_activity_GBq)
        
        with torch.inference_mode():
            volume: torch.Tensor = self.generator(*inputs)
            volume = np.squeeze(volume.cpu().numpy())
        volume = crop_to_original_shape(volume, pad_width, original_shape)

        return volume


    def from_small_patch(self, imgs, t=None, injected_activity_GBq=None, clinical_features=None):
        """
        Apply generator model to small patches.
        Patches are extracted and re-generated along x, y, z axes in a sliding window fashion.
        :return: dose map in the unit of Gy/GBq, same resolution as the input resampled image
        """
        imgs_tensors = [self.__img_to_batched_tensor(img[np.newaxis, ...]) for img in imgs] # (1, x, y, z)
        
        patch_size = self.patch_size
        stride = self.stride
        i_x, i_y, i_z = imgs[0].shape
        volume = np.zeros(shape=(i_x, i_y, i_z))
        count_matrix = np.zeros(shape=(i_x, i_y, i_z))
                
        auxiliar_tensors = []
        if clinical_features is not None: # with clinical features
            clinical_features = torch.from_numpy(clinical_features[np.newaxis,...]).float().to(self.device)
            auxiliar_tensors.append(clinical_features)
        if t is not None:
            t = torch.from_numpy(np.array([t])).float().to(self.device)
            auxiliar_tensors.append(t)
        if injected_activity_GBq is not None:
            injected_activity_GBq = torch.from_numpy(np.array([injected_activity_GBq])).float().to(self.device)
            auxiliar_tensors.append(injected_activity_GBq)

        with torch.inference_mode():
            nx = (i_x - patch_size) // stride + 1
            ny = (i_y - patch_size) // stride + 1
            nz = (i_z - patch_size) // stride + 1
            total_patches = nx * ny * nz
            processed_patches = 0
            for x, y, z in itertools.product(range(nx), range(ny), range(nz)):
                x_patches = [imgt[:, :, x * stride:x * stride + patch_size, y * stride:y * stride + patch_size, z * stride:z * stride + patch_size] for imgt in imgs_tensors]
                # Apply generator model to small patch
                inputs = x_patches + auxiliar_tensors
                patch: torch.Tensor = self.generator(*inputs)
                patch = np.squeeze(patch.cpu().numpy())
                volume[x * stride:x * stride + patch_size, y * stride:y * stride + patch_size,
                       z * stride:z * stride + patch_size] += patch
                count_matrix[x * stride:x * stride + patch_size, y * stride:y * stride + patch_size,
                             z * stride:z * stride + patch_size] += np.ones(patch.shape)
                processed_patches += 1
        count_matrix[count_matrix == 0] = 1
        volume /= count_matrix
        volume = np.nan_to_num(volume, nan=0.0)
        return volume









class SPECTDoseMapPredictor(DoseMapPredictor):
    def __init__(self, model:torch.nn.Module, model_weight_path:str, prediction_method:str='from_small_patch', input_voxel_size=(1.65, 1.65, 1.65), patch_size:int=64,
                 device:str="cpu", stride=16, use_CT=True, use_PET=True, use_clinical_data=False):
        super(SPECTDoseMapPredictor, self).__init__(model, model_weight_path, prediction_method, input_voxel_size, patch_size, device, stride)
        self.use_CT = use_CT
        self.use_PET = use_PET
        self.use_clinical_data = use_clinical_data
        
    def normalize_SPECT_image(self, x, normalization='linear-scale'):
        if normalization == 'individual-min-max':
            x = (x - np.min(x)) / (np.max(x) - np.min(x))
        elif normalization == 'linear-scale':
            x = x / 1e5
        elif normalization == 'log-scale':
            x = np.log1p(x) / 10.0
        else:
            raise ValueError("Invalid normalization method. Use suv-mean, suv-max, individual-min-max")
        return x
        
        
    def predict_from_nifti(self, SPECT_path, CT_path, PET_path, acquisition_time_h, out_dose_map_path, clinical_features=None, 
                        spect_normalization='linear-scale', is_PET_SUV=True, pet_normalization='suv-max', 
                        patient_weight_kg=70, pretherapy_injected_activity_MBq=130, injected_activity_GBq=None):
        """
        Generate dose map from SPECT image.
        :param patient_weight: Patient weight in kg. Default is 70 kg.
        :param pretherapy_injected_activity: Pretherapy injected activity in MBq. Default is 130 MBq for Munich Ga68 data.
        :return: Path of the generated dose map.
        """

        SPECT_nii = nib.load(SPECT_path)
        header = SPECT_nii.header
        affine = SPECT_nii.affine
        array_SPECT_init = np.array(SPECT_nii.get_fdata(), np.float32)
        current_voxel_size = header.get_zooms()[:3]
        array_SPECT, zoom_factors = resample_3D_image(array_SPECT_init, current_voxel_size, self.input_voxel_size)
        array_SPECT = np.clip(array_SPECT, 0, np.inf)
        array_SPECT = self.normalize_SPECT_image(array_SPECT, spect_normalization)
        
        array_CT = self.load_and_minmax_normalize_array(CT_path, default_shape=array_SPECT.shape) # Normalize CT to 0-1
        
        if PET_path is None or not os.path.exists(PET_path):
            array_PET = np.zeros_like(array_SPECT)
        else:
            PET_nii = nib.load(PET_path)
            array_PET = np.array(PET_nii.get_fdata(), np.float32)
            array_PET, _ = resample_3D_image(array_PET, PET_nii.header.get_zooms()[:3], self.input_voxel_size)
            array_PET = np.clip(array_PET, 0, np.inf)
            if not is_PET_SUV:
                array_PET = array_PET * 1e-3 / pretherapy_injected_activity_MBq * patient_weight_kg  # SUV(g/ml) = kBq/ml / injected_activity_MBq * patient_weight_kg
            array_PET = self.normalize_PET_image(array_PET, pet_normalization)
        
        assert array_SPECT.shape == array_CT.shape, f"Input SPECT image and input CT have different shapes: {array_SPECT.shape} vs {array_CT.shape}"
        assert array_SPECT.shape == array_PET.shape, f"Input SPECT image and input PET have different shapes: {array_SPECT.shape} vs {array_PET.shape}"
        
        imgs_input = [array_SPECT,]
        if self.use_CT:
            imgs_input.append(array_CT)
        if self.use_PET:
            imgs_input.append(array_PET)
        if self.method == 'from_whole_volume':
            volume = self.from_whole_volume(imgs_input, acquisition_time_h, injected_activity_GBq, clinical_features)
        elif self.method == 'from_small_patch':
            volume = self.from_small_patch(imgs_input, acquisition_time_h, injected_activity_GBq, clinical_features)
        else:
            raise ValueError("Invalid method. Choose from_small_patch and from_whole_volume")

        out_dose_map = post_process_dose_map(volume)
        # rescale the dose map to the original PET image size
        out_dose_map = zoom(out_dose_map, 1. / zoom_factors, order=1)
        assert out_dose_map.shape == array_SPECT_init.shape, \
            f"Dose map shape {out_dose_map.shape} does not match the input PET image shape {array_SPECT_init.shape}."
        nib.save(nib.Nifti1Image(out_dose_map, affine), out_dose_map_path)
        return out_dose_map_path
    
