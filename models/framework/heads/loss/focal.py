import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss
    """
    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor = None, reduction: str = 'mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Compute standard cross entropy loss (unreduced)
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        
        # Get the probabilities of the true classes
        pt = torch.exp(-ce_loss)
        
        # Apply the focal loss formula
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        # Apply alpha weighting if provided
        if self.alpha is not None:
            # Move alpha to the same device as targets if necessary
            if self.alpha.device != targets.device:
                self.alpha = self.alpha.to(targets.device)
            alpha_t = self.alpha.gather(0, targets)
            focal_loss = focal_loss * alpha_t
            
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss