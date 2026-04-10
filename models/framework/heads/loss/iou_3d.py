import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional

class RotatedIoU3DLoss(nn.Module):
    """Calculate the IoU loss (1-IoU) of rotated bounding boxes. 

    Args:
        mode (str): 'iou' for intersection over union or 'diou' for
            distance-iou loss. Defaults to 'iou'.
        reduction (str): Method to reduce losses.
            The valid reduction method are 'none', 'sum' or 'mean'.
            Defaults to 'mean'.
        loss_weight (float): Weight of loss. Defaults to 1.0.
    """

    def __init__(self,
                 mode: str = 'iou',
                 reduction: str = 'mean',
                 loss_weight: float = 1.0) -> None:
        super().__init__()
        assert mode in ['iou', 'diou']
        self.mode = mode
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.loss = self.rotated_iou_3d_loss if mode == 'iou' \
            else self.rotated_diou_3d_loss

    def forward(self,
                pred: Tensor,
                target: Tensor,
                weight: Optional[Tensor] = None,
                reduction_override: Optional[str] = None) -> Tensor:
        """Forward function of loss calculation.

        Args:
            pred (Tensor): Bbox predictions with shape [M, 7]
                (x, y, z, w, l, h, alpha).
            target (Tensor): Bbox targets (gt) with shape [M, 7]
                (x, y, z, w, l, h, alpha).
            weight (Tensor, optional): Weight of loss.
                Defaults to None.
            reduction_override (str, optional): Method to reduce losses.
                The valid reduction method are 'none', 'sum' or 'mean'.
                Defaults to None.

        Returns:
            Tensor: IoU loss between predictions and targets.
        """
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override and reduction_override != 'none' else self.reduction)
        if weight is not None and weight.dim() > 1:
            weight = weight.mean(-1)
        
        loss = self.loss_weight * self.loss(
            pred,
            target,
            weight,
            reduction=reduction)

        return loss

    def rotated_iou_3d_loss(self, pred, target, weight=None, reduction='mean'):
        """Calculate the IoU loss (1-IoU) of two sets of rotated bounding boxes.
        Note that predictions and targets are one-to-one corresponded.

        Args:
            pred (torch.Tensor): Bbox predictions with shape [M, 7]
                (x, y, z, w, l, h, alpha).
            target (torch.Tensor): Bbox targets (gt) with shape [M, 7]
                (x, y, z, w, l, h, alpha).

        Returns:
            torch.Tensor: IoU loss between predictions and targets.
        """
        assert pred.dim() == 2 and target.dim() == 2
        assert pred.size(0) == target.size(0)

        loss = 1 - self.diff_iou_rotated_3d(pred, target)
        
        # Apply weights and reduction
        return self._apply_weight_reduction(loss, weight, reduction)

    def rotated_diou_3d_loss(self, pred, target, weight=None, reduction='mean'):
        """Calculate the DIoU loss (1-DIoU) of two sets of rotated bounding boxes.
        Note that predictions and targets are one-to-one corresponded.

        Args:
            pred (torch.Tensor): Bbox predictions with shape [M, 7]
                (x, y, z, w, l, h, alpha).
            target (torch.Tensor): Bbox targets (gt) with shape [M, 7]
                (x, y, z, w, l, h, alpha).

        Returns:
            torch.Tensor: IoU loss between predictions and targets.
        """
        assert pred.dim() == 2 and target.dim() == 2
        assert pred.size(0) == target.size(0)

        diou_loss = 1 - self.diff_diou_rotated_3d(pred, target)

        return self._apply_weight_reduction(diou_loss, weight, reduction)

    def _apply_weight_reduction(self, loss, weight, reduction):
        """Apply optional per-sample weighting and reduce the loss tensor.

        Args:
            loss (Tensor): Per-sample loss values (shape [...]).
            weight (Optional[Tensor]): Per-sample weights broadcastable to `loss`, or None.
            reduction (str): Reduction mode: 'none', 'mean' or 'sum'.

        Returns:
            Tensor: Reduced loss according to `reduction`.
        """
        if weight is not None:
            loss = loss * weight
            
        if reduction == 'mean':
            if weight is not None:
                loss = loss.sum() / weight.sum()
            else:
                loss = loss.mean()
        elif reduction == 'sum':
            loss = loss.sum()
            
        return loss

    @staticmethod
    def _iou_3d_components(box3d1: Tensor, box3d2: Tensor):
        """Shared computations used by both IoU and DIoU functions.

        Computes 2D corner polygons, 2D intersection area, Z-overlaps, and
        3D intersection/union volumes for pairs of rotated 3D boxes.

        Args:
            box3d1 (Tensor): Tensor of shape (..., 7) with (x, y, z, w, l, h, yaw).
            box3d2 (Tensor): Tensor of shape (..., 7) with same format as box3d1.

        Returns:
            Tuple containing:
                - intersection_3d (Tensor): 3D intersection volumes.
                - union_3d (Tensor): 3D union volumes.
                - corners1, corners2 (Tensor): 2D corner coordinates for each box set.
                - zmin1, zmax1, zmin2, zmax2 (Tensor): z extents for each box set.
        """
        # 2D rotated boxes: (x, y, w, h, yaw). Initial implementation used advanced indexing which caused torch.compile bugs.
        box1_2d = torch.stack((box3d1[..., 0], box3d1[..., 1], box3d1[..., 3], box3d1[..., 4], box3d1[..., 6]), dim=-1)
        box2_2d = torch.stack((box3d2[..., 0], box3d2[..., 1], box3d2[..., 3], box3d2[..., 4], box3d2[..., 6]), dim=-1)

        corners1 = RotatedIoU3DLoss.box2corners(box1_2d)
        corners2 = RotatedIoU3DLoss.box2corners(box2_2d)

        intersection_2d, _ = RotatedIoU3DLoss.oriented_box_intersection_2d(
            corners1, corners2
        )

        # Z extents
        zc1, h1 = box3d1[..., 2], box3d1[..., 5]
        zc2, h2 = box3d2[..., 2], box3d2[..., 5]

        zmin1 = zc1 - 0.5 * h1
        zmax1 = zc1 + 0.5 * h1
        zmin2 = zc2 - 0.5 * h2
        zmax2 = zc2 + 0.5 * h2

        z_overlap = (torch.minimum(zmax1, zmax2) -
                    torch.maximum(zmin1, zmin2)).clamp_(min=0.)

        intersection_3d = intersection_2d * z_overlap

        volume1 = box3d1[..., 3] * box3d1[..., 4] * h1
        volume2 = box3d2[..., 3] * box3d2[..., 4] * h2

        union_3d = volume1 + volume2 - intersection_3d

        return (
            intersection_3d,
            union_3d,
            corners1,
            corners2,
            zmin1,
            zmax1,
            zmin2,
            zmax2,
        )
    
    @staticmethod
    def diff_diou_rotated_3d(box3d1: Tensor, box3d2: Tensor) -> Tensor:
        """Compute differentiable DIoU (IoU - normalized center distance) for 3D boxes.

        Args:
            box3d1 (Tensor): Tensor of shape (..., 7) representing first set of boxes.
            box3d2 (Tensor): Tensor of shape (..., 7) representing second set of boxes.

        Returns:
            Tensor: DIoU value for each box pair.
        """
        (
            inter,
            union,
            corners1,
            corners2,
            zmin1,
            zmax1,
            zmin2,
            zmax2,
        ) = RotatedIoU3DLoss._iou_3d_components(box3d1, box3d2)

        # AABB enclosing box
        x1_min, y1_min = corners1.amin(dim=2).unbind(-1)
        x1_max, y1_max = corners1.amax(dim=2).unbind(-1)

        x2_min, y2_min = corners2.amin(dim=2).unbind(-1)
        x2_max, y2_max = corners2.amax(dim=2).unbind(-1)

        x_min = torch.minimum(x1_min, x2_min)
        y_min = torch.minimum(y1_min, y2_min)
        z_min = torch.minimum(zmin1, zmin2)

        x_max = torch.maximum(x1_max, x2_max)
        y_max = torch.maximum(y1_max, y2_max)
        z_max = torch.maximum(zmax1, zmax2)

        # Center distance (x, y, z)
        center_diff = box3d1[..., :3] - box3d2[..., :3]
        r2 = (center_diff ** 2).sum(dim=-1)

        # Diagonal length of enclosing box
        c2 = (x_max - x_min).square() \
        + (y_max - y_min).square() \
        + (z_max - z_min).square()

        c2.clamp_(min=1e-8)

        return inter / union.clamp_(min=1e-8) - r2 / c2
    
    @staticmethod
    def diff_iou_rotated_3d(box3d1: Tensor, box3d2: Tensor) -> Tensor:
        """Compute differentiable IoU for rotated 3D boxes.

        Args:
            box3d1 (Tensor): Tensor of shape (..., 7) representing first set of boxes.
            box3d2 (Tensor): Tensor of shape (..., 7) representing second set of boxes.

        Returns:
            Tensor: IoU value for each box pair.
        """
        inter, union, *_ = RotatedIoU3DLoss._iou_3d_components(box3d1, box3d2)
        return inter / union.clamp_(min=1e-8)

    @staticmethod
    def box2corners(box: torch.Tensor) -> torch.Tensor:
        """
        Convert rotated 2D boxes to corner coordinates.

        Args:
            box (Tensor): (M, 5) with (x, y, w, h, alpha)

        Returns:
            Tensor: (M, 4, 2) corner coordinates
        """
        x_center = box[:, 0:1]
        y_center = box[:, 1:2]
        w = box[:, 2:3]
        h = box[:, 3:4]
        a = box[:, 4:5]

        base_corners = box.new_tensor([
            [ 0.5,  0.5],
            [-0.5,  0.5],
            [-0.5, -0.5],
            [ 0.5, -0.5],
        ]).unsqueeze(0)  # (1, 4, 2)

        # Scale by width / height → (M, 4, 2)
        x_scaled = base_corners[..., 0] * w
        y_scaled = base_corners[..., 1] * h

        # Rotation parameters
        sin_a = torch.sin(a)
        cos_a = torch.cos(a)

        # Rotation
        x_rot = x_scaled * cos_a - y_scaled * sin_a
        y_rot = x_scaled * sin_a + y_scaled * cos_a

        # Translate
        corners = torch.stack((x_rot + x_center, y_rot + y_center), dim=-1)

        return corners

    @staticmethod
    def oriented_box_intersection_2d(corners1, corners2):
        """Compute intersection areas of pairs of 2D rotated boxes.

        Args:
            corners1 (Tensor): (M, 4, 2) corner coordinates of first box set.
            corners2 (Tensor): (M, 4, 2) corner coordinates of second box set.

        Returns:
            Tuple[Tensor, Tensor]: (area, sorted_vertices) where `area` is the
                intersection area per box pair and `sorted_vertices` are the
                polygon vertices used to compute the area.
        """
        intersections, valid_mask = RotatedIoU3DLoss._box_intersection(corners1, corners2)
        c12, c21 = RotatedIoU3DLoss._box_in_box(corners1, corners2)
        vertices, mask = RotatedIoU3DLoss._build_vertices(corners1, corners2, c12, c21, intersections, valid_mask)
        sorted_indices, sorted_vertices, sorted_mask = RotatedIoU3DLoss._sort_vertices_py(vertices, mask)
        return RotatedIoU3DLoss._calculate_area(sorted_vertices, sorted_mask)

    @staticmethod
    def _box_intersection(corners1: Tensor, corners2: Tensor):
        """Find intersection points of rectangles.
        Convention: if two edges are collinear, there is no intersection point.

        Args:
            corners1 (Tensor): (M, 4, 2) First batch of boxes.
            corners2 (Tensor): (M, 4, 2) Second batch of boxes.

        Returns:
            Tuple:
            - Tensor: (M, 4, 4, 2) Intersections.
            - Tensor: (M, 4, 4) Valid intersections mask.
        """
        EPSILON = 1e-8
        
        # Initial implementation used advanced indexing which caused torch.compile bugs.
        line1 = torch.cat([corners1, torch.stack([corners1[:, 1], corners1[:, 2], corners1[:, 3], corners1[:, 0]], dim=1)], dim=-1)
        line2 = torch.cat([corners2, torch.stack([corners2[:, 1], corners2[:, 2], corners2[:, 3], corners2[:, 0]], dim=1)], dim=-1)
        
        line1_ext = line1.unsqueeze(2)
        line2_ext = line2.unsqueeze(1)
        
        x1, y1, x2, y2 = line1_ext.split([1, 1, 1, 1], dim=-1)
        x3, y3, x4, y4 = line2_ext.split([1, 1, 1, 1], dim=-1)
        
        # math: https://en.wikipedia.org/wiki/Line%E2%80%93line_intersection
        numerator_t = (x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)
        denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        
        t = numerator_t / (denominator + EPSILON)
        t_mask_zeros = (denominator == 0.0)
        t = torch.where(t_mask_zeros, torch.full_like(t, -1.0), t)
        
        mask_t = (t > 0) & (t < 1)  # intersection on line segment 1
        numerator_u = (x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)
        
        u = -numerator_u / (denominator + EPSILON)
        u_mask_zeros = (denominator == 0.0)
        u = torch.where(u_mask_zeros, torch.full_like(u, -1.0), u)
        
        mask_u = (u > 0) & (u < 1)
        mask = mask_t * mask_u
        # overwrite with EPSILON. otherwise numerically unstable
        t = numerator_t / (denominator + EPSILON)
        intersections = torch.stack([x1 + t * (x2 - x1), y1 + t * (y2 - y1)], dim=-1)
        intersections = intersections * mask.float().unsqueeze(-1)
        
        return intersections, mask

    def _box1_in_box2(corners1: Tensor, corners2: Tensor) -> Tensor:
        """Check whether each corner of a set of boxes lies inside another box.

        Args:
            corners1 (Tensor): (M, 4, 2) corner coordinates for the first boxes.
            corners2 (Tensor): (M, 4, 2) corner coordinates for the second boxes.

        Returns:
            Tensor: Boolean mask of shape (M, 4) where True indicates the
                corresponding corner of `corners1` is inside the polygon defined
                by `corners2`.
        """
        EPS = 1e-8

        a = corners2[:, 0:1, :]   # (M,1,2)
        b = corners2[:, 1:2, :]
        d = corners2[:, 3:4, :]

        ab = b - a                # (M,1,2)
        ad = d - a
        am = corners1 - a         # (M,4,2)

        ab_dot_am = torch.einsum("mij,mkj->mk", ab, am)
        ad_dot_am = torch.einsum("mij,mkj->mk", ad, am)

        ab_norm = torch.einsum("mij,mij->mi", ab, ab).clamp_(min=EPS)
        ad_norm = torch.einsum("mij,mij->mi", ad, ad).clamp_(min=EPS)

        t = ab_dot_am / ab_norm
        u = ad_dot_am / ad_norm

        return (t > -1e-6) & (t < 1 + 1e-6) & (u > -1e-6) & (u < 1 + 1e-6)

    @staticmethod
    def _box_in_box(corners1, corners2):
        """Return masks indicating whether corners of each box lie in the other box.

        Args:
            corners1 (Tensor): (M, 4, 2) corners for first set of boxes.
            corners2 (Tensor): (M, 4, 2) corners for second set of boxes.

        Returns:
            Tuple[Tensor, Tensor]: (c1_in_2, c2_in_1) boolean masks of shape (M, 4).
        """
        c1_in_2 = RotatedIoU3DLoss._box1_in_box2(corners1, corners2)
        c2_in_1 = RotatedIoU3DLoss._box1_in_box2(corners2, corners1)
        return c1_in_2, c2_in_1

    @staticmethod
    def _build_vertices(corners1, corners2, c1_in_2, c2_in_1, intersections, valid_mask):
        """Construct a vertex list and presence mask for polygon intersections.

        Args:
            corners1, corners2 (Tensor): (M, 4, 2) corner coordinates for boxes.
            c1_in_2, c2_in_1 (Tensor): (M, 4) boolean masks of corners contained in the other box.
            intersections (Tensor): Intersection points tensor from `_box_intersection`.
            valid_mask (Tensor): Boolean mask for which intersections are valid.

        Returns:
            Tuple[Tensor, Tensor]: (vertices, mask) concatenated across sources for
                later sorting and area computation.
        """
        M = corners1.shape[0]
        vertices = torch.cat((corners1, corners2, intersections.reshape(M, -1, 2)), dim=1)
        mask = torch.cat((c1_in_2, c2_in_1, valid_mask.reshape(M, -1)), dim=1)
        return vertices, mask

    @staticmethod
    def _sort_vertices_py(vertices: Tensor, mask: Tensor):
        """Sort polygon vertices in counter-clockwise order for each item.

        Args:
            vertices (Tensor): (M, K, 2) candidate vertices for each polygon.
            mask (Tensor): (M, K) boolean presence mask for the vertices.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: (sorted_idx, sorted_vertices, sorted_mask)
                where sorted_idx is the permutation indices, sorted_vertices are the
                vertices reordered counter-clockwise, and sorted_mask is the
                reordered presence mask.
        """
        num_valid = mask.sum(dim=1, keepdim=True).clamp(min=1) # (M,1)
        masked_vertices = vertices * mask.unsqueeze(-1) # (M,K,2)
        mean_val = masked_vertices.sum(dim=1, keepdim=True) / num_valid.unsqueeze(-1) # (M,1,2)

        diff = vertices - mean_val # (M,K,2)
        angles = torch.atan2(diff[..., 1], diff[..., 0])
        angles.masked_fill_(~mask.bool(), 100.0)

        sorted_idx = torch.argsort(angles, dim=1)

        sorted_vertices = torch.gather(vertices, 1, sorted_idx.unsqueeze(-1).expand(-1, -1, 2))
        sorted_mask = torch.gather(mask, 1, sorted_idx)

        return sorted_idx, sorted_vertices, sorted_mask

    @staticmethod
    def _calculate_area(sorted_vertices, sorted_mask):
        """
        Calculate area using shoelace formula.
        sorted_vertices: (M,K,2)
        sorted_mask:     (M,K)
        """
        clean_vertices = sorted_vertices * sorted_mask.float().unsqueeze(-1) # (M,K,2)
        next_vertices = torch.roll(clean_vertices, shifts=-1, dims=1)

        x = clean_vertices[..., 0]
        y = clean_vertices[..., 1]
        x_next = next_vertices[..., 0]
        y_next = next_vertices[..., 1]

        cross_prod = x * y_next - x_next * y
        chain_sum = cross_prod.sum(dim=1)

        num_valid = sorted_mask.sum(dim=1).long()
        last_idx = (num_valid - 1).clamp(min=0) # (M,)
        last_valid_vertex = torch.gather(clean_vertices, 1, last_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, 1, 2)).squeeze(1) # (M,2)
        first_valid_vertex = clean_vertices[:, 0, :]

        closing_term = last_valid_vertex[..., 0] * first_valid_vertex[..., 1] - \
                    first_valid_vertex[..., 0] * last_valid_vertex[..., 1]

        total_area = 0.5 * torch.abs(chain_sum + closing_term)

        return total_area, sorted_vertices

class AxisAlignedIoU3DLoss(nn.Module):
    """Calculate the IoU loss (1-IoU) of axis-aligned 3D bounding boxes. 

    Args:
        mode (str): 'iou' for intersection over union or 'diou' for
            distance-iou loss. Defaults to 'iou'.
        reduction (str): Method to reduce losses.
            The valid reduction method are 'none', 'sum' or 'mean'.
            Defaults to 'mean'.
        loss_weight (float): Weight of loss. Defaults to 1.0.
    """

    def __init__(self,
                 mode: str = 'iou',
                 reduction: str = 'mean',
                 loss_weight: float = 1.0) -> None:
        super().__init__()
        assert mode in ['iou', 'diou']
        self.mode = mode
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.loss = self.axis_aligned_iou_3d_loss if mode == 'iou' \
            else self.axis_aligned_diou_3d_loss

    def forward(self,
                pred: Tensor,
                target: Tensor,
                weight: Optional[Tensor] = None,
                reduction_override: Optional[str] = None) -> Tensor:
        """Forward function of loss calculation.

        Args:
            pred (Tensor): Bbox predictions with shape [M, 6]
                (x, y, z, w, l, h).
            target (Tensor): Bbox targets (gt) with shape [M, 6]
                (x, y, z, w, l, h).
            weight (Tensor, optional): Weight of loss.
                Defaults to None.
            reduction_override (str, optional): Method to reduce losses.
                The valid reduction method are 'none', 'sum' or 'mean'.
                Defaults to None.

        Returns:
            Tensor: loss between predictions and targets.
        """
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override and reduction_override != 'none' else self.reduction)
        if weight is not None and weight.dim() > 1:
            weight = weight.mean(-1)
        
        loss = self.loss_weight * self.loss(
            pred,
            target,
            weight,
            reduction=reduction)

        return loss

    def axis_aligned_iou_3d_loss(self, pred, target, weight=None, reduction='mean'):
        """Calculate the IoU loss (1-IoU) of two sets of axis-aligned bounding boxes.
        Note that predictions and targets are one-to-one corresponded.

        Args:
            pred (torch.Tensor): Bbox predictions with shape [M, 6]
                (x, y, z, w, l, h).
            target (torch.Tensor): Bbox targets (gt) with shape [M, 6]
                (x, y, z, w, l, h).
            weight (torch.Tensor, optional): Weight of loss. Defaults to None.
            reduction (str): Method to reduce losses. Defaults to 'mean'.

        Returns:
            torch.Tensor: IoU loss between predictions and targets.
        """
        assert pred.dim() == 2 and target.dim() == 2
        assert pred.size(0) == target.size(0)

        loss = 1 - self.diff_iou_3d(pred, target)
        return self._apply_weight_reduction(loss, weight, reduction)

    def axis_aligned_diou_3d_loss(self, pred, target, weight=None, reduction='mean'):
        """Calculate the DIoU loss (1-DIoU) of two sets of axis-aligned bounding boxes.
        Note that predictions and targets are one-to-one corresponded.

        Args:
            pred (torch.Tensor): Bbox predictions with shape [M, 6]
                (x, y, z, w, l, h).
            target (torch.Tensor): Bbox targets (gt) with shape [M, 6]
                (x, y, z, w, l, h).
            weight (torch.Tensor, optional): Weight of loss. Defaults to None.
            reduction (str): Method to reduce losses. Defaults to 'mean'.

        Returns:
            torch.Tensor: DIoU loss between predictions and targets.
        """
        assert pred.dim() == 2 and target.dim() == 2
        assert pred.size(0) == target.size(0)

        diou_loss = 1 - self.diff_diou_3d(pred, target)
        return self._apply_weight_reduction(diou_loss, weight, reduction)

    def _apply_weight_reduction(self, loss, weight, reduction):
        """Apply optional per-sample weighting and reduce the loss tensor.

        Args:
            loss (Tensor): Per-sample loss values.
            weight (Optional[Tensor]): Per-sample weights broadcastable to `loss`, or None.
            reduction (str): Reduction mode: 'none', 'mean' or 'sum'.

        Returns:
            Tensor: Reduced loss according to `reduction`.
        """
        if weight is not None:
            loss = loss * weight
        if reduction == 'mean':
            if weight is not None:
                loss = loss.sum() / weight.sum()
            else:
                loss = loss.mean()
        elif reduction == 'sum':
            loss = loss.sum()
        return loss

    @staticmethod
    def _iou_3d_components(box3d1: Tensor, box3d2: Tensor):
        """Shared computations used by both IoU and DIoU functions.

        Computes intersection volumes, union volumes, and min/max extents for pairs of axis-aligned 3D boxes.

        Args:
            box3d1 (Tensor): Tensor of shape (..., 6) with (x, y, z, w, l, h).
            box3d2 (Tensor): Tensor of shape (..., 6) with same format as box3d1.

        Returns:
            Tuple containing:
                - inter_vol (Tensor): 3D intersection volumes.
                - union_vol (Tensor): 3D union volumes.
                - min1, max1, min2, max2 (Tensor): xyz extents for each box set.
        """
        # box3d1: (..., 6) [x, y, z, w, l, h]
        min1 = box3d1[..., :3] - box3d1[..., 3:6] / 2
        max1 = box3d1[..., :3] + box3d1[..., 3:6] / 2
        min2 = box3d2[..., :3] - box3d2[..., 3:6] / 2
        max2 = box3d2[..., :3] + box3d2[..., 3:6] / 2

        inter_min = torch.max(min1, min2)
        inter_max = torch.min(max1, max2)
        inter_vol = torch.clamp(inter_max - inter_min, min=0.0).prod(dim=-1)

        vol1 = box3d1[..., 3:6].prod(dim=-1)
        vol2 = box3d2[..., 3:6].prod(dim=-1)
        union_vol = vol1 + vol2 - inter_vol

        return inter_vol, union_vol, min1, max1, min2, max2

    @staticmethod
    def diff_diou_3d(box3d1: Tensor, box3d2: Tensor) -> Tensor:
        """Compute differentiable DIoU (IoU - normalized center distance) for 3D boxes.

        Args:
            box3d1 (Tensor): Tensor of shape (..., 6) representing first set of boxes.
            box3d2 (Tensor): Tensor of shape (..., 6) representing second set of boxes.

        Returns:
            Tensor: DIoU value for each box pair.
        """
        inter, union, min1, max1, min2, max2 = AxisAlignedIoU3DLoss._iou_3d_components(box3d1, box3d2)

        x_min = torch.minimum(min1[..., 0], min2[..., 0])
        y_min = torch.minimum(min1[..., 1], min2[..., 1])
        z_min = torch.minimum(min1[..., 2], min2[..., 2])

        x_max = torch.maximum(max1[..., 0], max2[..., 0])
        y_max = torch.maximum(max1[..., 1], max2[..., 1])
        z_max = torch.maximum(max1[..., 2], max2[..., 2])

        center_diff = box3d1[..., :3] - box3d2[..., :3]
        r2 = (center_diff ** 2).sum(dim=-1)

        c2 = (x_max - x_min).square() + (y_max - y_min).square() + (z_max - z_min).square()
        c2.clamp_(min=1e-8)

        return inter / torch.clamp(union, min=1e-8) - r2 / c2

    @staticmethod
    def diff_iou_3d(box3d1: Tensor, box3d2: Tensor) -> Tensor:
        """Compute differentiable IoU for axis-aligned 3D boxes.

        Args:
            box3d1 (Tensor): Tensor of shape (..., 6) representing first set of boxes.
            box3d2 (Tensor): Tensor of shape (..., 6) representing second set of boxes.

        Returns:
            Tensor: IoU value for each box pair.
        """
        inter, union, _, _, _, _ = AxisAlignedIoU3DLoss._iou_3d_components(box3d1, box3d2)
        return inter / torch.clamp(union, min=1e-8)