import torch
import numpy as np
from torchvision import transforms
import itertools
import random
from scipy.ndimage import rotate

class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, input_data_list:list, target_data):
        for t in self.transforms:
            input_data_list, target_data = t(input_data_list, target_data)
        return input_data_list, target_data
    
    
class RandomCompose(object):
    def __init__(self, transforms, num_operations=2):
        self.transforms = transforms
        self.n = num_operations

    def __call__(self, input_data_list:list, target_data):
        for t in random.choices(self.transforms, k=self.n):
            input_data_list, target_data = t(input_data_list, target_data)
        return input_data_list, target_data


class HorizontalFlip(object):
    def __init__(self, flip_prob=0.5):
        """
        Initialize the transform with flip probability.

        Args:
            flip_prob (float): Probability of left-right flipping (default: 0.5).
        """
        self.flip_prob = flip_prob

    def __call__(self, input_data_list:list, target_data):
        xs = input_data_list + [target_data]
        xs = [torch.from_numpy(x) if isinstance(x, np.ndarray) else x for x in xs]
        # Randomly flip along each axis
        if self.flip_prob > 0 and  random.random() < self.flip_prob:
            xs = [torch.flip(x, dims=[0]) for x in xs] # Flip along the x-axis # left-right flip
        return xs[:-1], xs[-1]


class Rotation(object):
    def __init__(self, max_angle=10.0):
        self.max_angle = max_angle
    
    def __call__(self, input_data_list, target_data):
        xs = input_data_list + [target_data]
        xs = [torch.from_numpy(x) if isinstance(x, np.ndarray) else x for x in xs]
        xs_return = []
        angle = random.uniform(-self.max_angle, self.max_angle)
        axes = random.sample([(0,1), (0,2), (1,2)], 1)[0]
        for x in xs:
            rotated_data = rotate(x, angle, axes=axes, reshape=False, mode='constant', cval=0, order=1)
            xs_return.append(rotated_data)
        return xs_return[:-1], xs_return[-1]
    

class RandomMasking3D(object):
    def __init__(self, mask_prob=0.1, min_mask_size=4, max_mask_size=16, num_masks=3):
        self.mask_prob = mask_prob
        self.min_mask_size = min_mask_size
        self.max_mask_size = max_mask_size
        self.num_masks = num_masks
    
    def __call__(self, input_data_list, target_data):
        """
        Randomly masks regions of a 3D medical image tensor.

        Parameters:
        - img (torch.Tensor): The input 3D image tensor of shape (C, D, H, W), where
        C is the number of channels, D is depth, H is height, and W is width.
        - mask_prob (float): Probability of masking a region.
        - min_mask_size (int): Minimum size of the masked region.
        - max_mask_size (int): Maximum size of the masked region.

        Returns:
        - torch.Tensor: The image tensor with masked regions.
        """
        # Get image dimensions
        
        xs = input_data_list + [target_data]
        xs = [torch.from_numpy(x) if isinstance(x, np.ndarray) else x for x in xs]
        D, H, W = xs[0].shape

        # Randomly determine whether to mask regions based on mask_prob
        if random.random() < self.mask_prob:
            for _ in range(self.num_masks):
                # Randomly select the size of the mask
                mask_d = random.randint(self.min_mask_size, min(D, self.max_mask_size))
                mask_h = random.randint(self.min_mask_size, min(H, self.max_mask_size))
                mask_w = random.randint(self.min_mask_size, min(W, self.max_mask_size))

                # Randomly select the top-left corner of the mask
                start_d = random.randint(0, D - mask_d)
                start_h = random.randint(0, H - mask_h)
                start_w = random.randint(0, W - mask_w)
                for img in xs:
                    # Apply the mask by setting the selected region to zero
                    img[start_d:start_d + mask_d, start_h:start_h + mask_h, start_w:start_w + mask_w] = 0

        return xs[:-1], xs[-1]

