import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Callable
from UniMD3D.models.framework.heads.loss.iou_3d import RotatedIoU3DLoss

class CornerLoss3D(nn.Module):
    """
    Calculate the corner distance loss between predicted and target 3D bounding boxes.

    Args:
        distance_loss (Callable, optional): Loss function to use for distance calculation. 
            Defaults to F.smooth_l1_loss.
        reduction (str, optional): Method to reduce losses. Valid options are 'none', 'sum' or 'mean'.
            Defaults to 'mean'.
        loss_weight (float, optional): Weight of loss. Defaults to 1.0.
    """
    def __init__(self,
                 distance_loss: Optional[Callable] = None,
                 reduction: str = 'mean',
                 loss_weight: float = 1.0) -> None:
        super().__init__()
        self.distance_loss = distance_loss if distance_loss is not None else F.smooth_l1_loss
        self.reduction = reduction
        self.loss_weight = loss_weight

    @torch.compiler.disable
    def forward(self,
                pred: torch.Tensor,
                target: torch.Tensor,
                weight: Optional[torch.Tensor] = None,
                reduction_override: Optional[str] = None) -> torch.Tensor:
        """
        Forward function of corner loss calculation.

        Args:
            pred (torch.Tensor): Bbox predictions with shape [M, 6] (x,y,z,w,l,h) 
                                 or [M, 7] (x,y,z,w,l,h,alpha).
            target (torch.Tensor): Bbox targets (gt) with matching shape.
            weight (torch.Tensor, optional): Weight of loss. Defaults to None.
            reduction_override (str, optional): Overrides the default reduction method.

        Returns:
            torch.Tensor: Corner distance loss.
        """
        assert pred.dim() == 2 and target.dim() == 2
        assert pred.shape == target.shape
        assert pred.shape[1] in (6, 7)

        if pred.shape[0] == 0:
            return torch.tensor(0.0, device=pred.device)
        
        # Deduce mode from shape (6 values -> axis aligned, 7 values -> oriented)
        axis_aligned = pred.shape[1] == 6

        pred_corners = self.get_corners(pred, axis_aligned)      # (M, 8, 3)
        target_corners = self.get_corners(target, axis_aligned)  # (M, 8, 3)

        if axis_aligned:
            # Calculate distance over corners and dimensions for axis-aligned (no orientation ambiguities)
            loss = self.distance_loss(pred_corners, target_corners, reduction='none') # (M, 8, 3)
            loss = loss.mean(dim=(1, 2)) # Average over 8 corners and 3 dimensions to get per-box loss (M,)
        else:
            # For rotated boxes, there are 4 cyclic permutations of corners that represent the same physical box
            # (corresponding to 0, 90, 180, 270 degree rotations, often paired with length/width swaps).
            indices = target_corners.new_tensor([
                [0, 1, 2, 3, 4, 5, 6, 7],
                [1, 2, 3, 0, 5, 6, 7, 4],
                [2, 3, 0, 1, 6, 7, 4, 5],
                [3, 0, 1, 2, 7, 4, 5, 6]
            ], dtype=torch.long)
            
            target_shifted = target_corners[:, indices, :] # (M, 4, 8, 3)
            pred_expanded = pred_corners.unsqueeze(1).expand(-1, 4, -1, -1) # (M, 4, 8, 3)
            
            l = self.distance_loss(pred_expanded, target_shifted, reduction='none') # (M, 4, 8, 3)
            l = l.mean(dim=(2, 3))
            loss, _ = torch.min(l, dim=1)  # (M,)

        reduction_to_use = reduction_override if reduction_override and reduction_override != 'none' else self.reduction
        
        if weight is not None:
            if weight.dim() > 1:
                weight = weight.mean(-1)
            loss = loss * weight
            
        if reduction_to_use == 'mean':
            if weight is not None:
                loss = loss.sum() / weight.sum().clamp(min=1e-8)
            else:
                loss = loss.mean()
        elif reduction_to_use == 'sum':
            loss = loss.sum()

        return self.loss_weight * loss

    @torch.compiler.disable
    def get_corners(self, boxes: torch.Tensor, axis_aligned: bool) -> torch.Tensor:
        """
        Convert boxes to 3D corner coordinates.

        Args:
            boxes (torch.Tensor): [M, 6] or [M, 7].
            axis_aligned (bool): True if axis aligned format.

        Returns:
            torch.Tensor: [M, 8, 3] corners.
        """
        x_center = boxes[:, 0:1]
        y_center = boxes[:, 1:2]
        z_center = boxes[:, 2:3]
        w = boxes[:, 3:4]
        l = boxes[:, 4:5]
        h = boxes[:, 5:6]

        if axis_aligned:
            # 8 corners for axis aligned
            # Base corners in 3D: [x, y, z] variations of ±0.5
            base_corners = boxes.new_tensor([
                [ 0.5,  0.5,  0.5],
                [-0.5,  0.5,  0.5],
                [-0.5, -0.5,  0.5],
                [ 0.5, -0.5,  0.5],
                [ 0.5,  0.5, -0.5],
                [-0.5,  0.5, -0.5],
                [-0.5, -0.5, -0.5],
                [ 0.5, -0.5, -0.5],
            ]).unsqueeze(0)  # (1, 8, 3)
            
            x_scaled = base_corners[..., 0] * w
            y_scaled = base_corners[..., 1] * l
            z_scaled = base_corners[..., 2] * h
            
            corners = torch.stack((
                x_scaled + x_center, 
                y_scaled + y_center, 
                z_scaled + z_center
            ), dim=-1)
            return corners
        else:
            # Get 4 2D corners for x,y plane using RotatedIoU3DLoss logic
            box_2d = boxes[:, [0, 1, 3, 4, 6]] # [x, y, w, l, alpha]
            corners_2d = RotatedIoU3DLoss.box2corners(box_2d) # (M, 4, 2)
            
            # Extend to 3D by adding ±h/2
            h_half = 0.5 * h
            corners_top = torch.cat([corners_2d, (z_center + h_half).unsqueeze(1).expand(-1, 4, -1)], dim=-1) # (M, 4, 3)
            corners_bottom = torch.cat([corners_2d, (z_center - h_half).unsqueeze(1).expand(-1, 4, -1)], dim=-1) # (M, 4, 3)
            
            corners = torch.cat([corners_top, corners_bottom], dim=1) # (M, 8, 3)
            return corners
