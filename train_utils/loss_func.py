import torch
import torch.nn as nn

class WeightedHuberLoss(nn.Module):
    def __init__(self, delta=1.0, alpha=1.0, beta=1.0):
        """
        Args:
        - delta: threshold parameter for Huber Loss
        - alpha: weight scaling factor for ground truth values
        - beta: constant offset for weights
        """
        super(WeightedHuberLoss, self).__init__()
        self.delta = delta
        self.alpha = alpha
        self.beta = beta
    
    def forward(self, y_pred, y_true):
        # Compute the absolute difference between prediction and ground truth
        abs_error = torch.abs(y_true - y_pred)
        
        # Create a weight map based on ground truth values
        weights = self.alpha * y_true + self.beta
        
        # Huber loss calculation
        quadratic = 0.5 * (abs_error ** 2)
        linear = self.delta * (abs_error - 0.5 * self.delta)
        
        # Apply Huber loss condition
        huber_loss = torch.where(abs_error <= self.delta, quadratic, linear)
        
        # Apply weights to the loss
        weighted_huber_loss = weights * huber_loss
        
        # Return the mean of the weighted loss
        return weighted_huber_loss.mean()
    
    
class WeightedL1Loss(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0):
        """
        Args:
        - alpha: weight scaling factor for ground truth values
        - beta: constant offset for weights
        """
        super(WeightedL1Loss, self).__init__()
        self.alpha = alpha
        self.beta = beta
    
    def forward(self, y_pred, y_true):
        # Compute the absolute difference between prediction and ground truth
        abs_error = torch.abs(y_true - y_pred)
        
        # Create a weight map based on ground truth values
        weights = self.alpha * y_true + self.beta
        
        # Apply weights to the loss
        weighted_l1_loss = weights * abs_error
        
        # Return the mean of the weighted loss
        return weighted_l1_loss.mean()


class NormalizedL1Loss(nn.Module):
    def __init__(self):
        super(NormalizedL1Loss, self).__init__()
    
    def forward(self, y_pred, y_true):
        abs_error = torch.abs(y_true - y_pred) / y_true.detach() # Normalize the error
        
        # Return the mean of the loss
        return abs_error.mean()
    

class GradientClippedLoss(nn.Module):
    def __init__(self, base_loss_fn, threshold):
        """
        Custom loss class that maintains the original loss value but cuts the gradient 
        for errors below a threshold during backpropagation.

        Args:
            base_loss_fn (callable): The base loss function (e.g., nn.MSELoss()).
            threshold (float): The error threshold below which gradients are zeroed out.
        """
        super(GradientClippedLoss, self).__init__()
        self.base_loss_fn = base_loss_fn
        self.threshold = threshold

    def forward(self, predictions, targets):
        """
        Computes the loss and modifies gradients for errors below the threshold.

        Args:
            predictions (torch.Tensor): The predicted values.
            targets (torch.Tensor): The ground truth values.

        Returns:
            torch.Tensor: The computed loss value.
        """
        # Compute the absolute error
        error = torch.abs(predictions - targets)

        # Mask gradients for errors below the threshold
        gradient_mask = (error > self.threshold).float()

        # Apply gradient clipping using stop-gradient (detach)
        filtered_predictions = predictions.detach() * (1 - gradient_mask) + predictions * gradient_mask

        # Recalculate the loss with detached predictions for gradient masking
        filtered_loss = self.base_loss_fn(filtered_predictions, targets)

        # Return the original loss value while the gradients are affected by the filtered loss
        return filtered_loss.mean()
