import torch
import torch.nn as nn
from torchvision.ops import sigmoid_focal_loss

class SigmoidFocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        """
        Args:
            alpha (float): Weighting factor for the rare class.
            gamma (float): Focusing parameter to down-weight easy examples.
            reduction (str): 'none', 'mean', or 'sum'.
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Logits (unnormalized predictions) of shape (N, C) or any shape.
            targets: Binary targets (0 or 1) of the exact same shape as inputs.
        """
        return sigmoid_focal_loss(
            inputs=inputs, 
            targets=targets, 
            alpha=self.alpha, 
            gamma=self.gamma, 
            reduction=self.reduction
        )