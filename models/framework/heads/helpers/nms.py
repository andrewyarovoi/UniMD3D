
import torch
from torch import Tensor
import os
from torch.utils.cpp_extension import load
from UniMD3D.models.framework.heads.loss.iou_3d import RotatedIoU3DLoss

# JIT Compilation Setup
try:
    _curr_dir = os.path.dirname(os.path.abspath(__file__))
    _root_dir = os.path.abspath(os.path.join(_curr_dir, '../../../../'))
    _ops_dir = os.path.join(_root_dir, 'ops', 'csrc')
    
    _sources = [
        os.path.join(_ops_dir, 'iou3d.cpp'),
        os.path.join(_ops_dir, 'iou3d_cuda.cu')
    ]
    
    _include_dirs = [
        _ops_dir,
        os.path.join(_ops_dir, 'common'),
        os.path.join(_ops_dir, 'common', 'cuda')
    ]
    
    print("Compiling UniMD3D CUDA ops...")
    _ext = load(
        name='unimd3d_ops',
        sources=_sources,
        extra_include_paths=_include_dirs,
        verbose=True
    )
    print("Successfully loaded compiled CUDA extension.")
except Exception as e:
    print(f"Warning: Failed to load compiled CUDA extension: {e}")
    print("Falling back to pure PyTorch implementation.")
    _ext = None

@torch.compiler.disable
@torch.no_grad()
def _nms3d_pure(boxes: Tensor, scores: Tensor, iou_threshold: float) -> Tensor:
    """
    3D NMS pure PyTorch implementation for oriented 3D bounding boxes.
    These bounding boxes are primarily evaluated from a Bird's Eye View (BEV).

    Args:
        boxes (Tensor): Predicted 3D bounding boxes of shape (N, 7),
            format [x, y, z, size_x, size_y, size_z, yaw/theta].
        scores (Tensor): Confidence scores for each box of shape (N,).
        iou_threshold (float): IoU overlap threshold to consider boxes as matching.

    Returns:
        Tensor: Indices of the boxes to keep after NMS, shape (M,).
    """
    assert boxes.size(1) == 7, 'Input boxes shape should be (N, 7)'
    
    sorted_scores, order = scores.sort(0, descending=True)
    boxes = boxes[order]
    keep = []
    
    while boxes.size(0) > 0:
        idx = order[0]
        keep.append(idx)
        if boxes.size(0) == 1:
            break
        current_box = boxes[0:1]
        other_boxes = boxes[1:]
        current_box_expanded = current_box.expand(other_boxes.size(0), 7)
        ious = RotatedIoU3DLoss.diff_iou_rotated_3d(current_box_expanded, other_boxes)
        mask = ious < iou_threshold
        boxes = other_boxes[mask]
        order = order[1:][mask]
        
    if len(keep) == 0:
        return torch.tensor([], dtype=torch.long, device=scores.device)
    return torch.tensor(keep, dtype=torch.long, device=scores.device)

@torch.compiler.disable
@torch.no_grad()
def nms3d_oriented(boxes: Tensor, scores: Tensor, iou_threshold: float) -> Tensor:
    """
    3D Non-Maximum Suppression (NMS) for oriented 3D bounding boxes.
    Delegates to compiled CUDA extension if available and tensors are on GPU,
    otherwise falls back to a pure PyTorch implementation.
    
    The IoU calculation primarily operates on the 2D Bird's Eye View (BEV) footprint.

    Args:
        boxes (Tensor): Predicted 3D bounding boxes of shape (N, 7),
            format [x, y, z, size_x, size_y, size_z, yaw/theta].
        scores (Tensor): Confidence scores for each box of shape (N,).
        iou_threshold (float): IoU overlap threshold for suppression.

    Returns:
        Tensor: Indices of the boxes to keep after NMS, shape (M,).
    """
    if _ext is not None and boxes.is_cuda:
        # CUDA Implementation requires sorted boxes
        order = scores.sort(0, descending=True)[1]
        boxes_sorted = boxes[order].contiguous()
        
        keep = boxes.new_zeros(boxes.size(0), dtype=torch.long)
        num_out = boxes.new_zeros(size=(), dtype=torch.long)
        
        _ext.iou3d_nms3d_forward(boxes_sorted, keep, num_out, float(iou_threshold))
        
        num = num_out.item()
        keep = keep[:num]
        
        # Map back to original indices
        return order[keep]
    else:
        return _nms3d_pure(boxes, scores, iou_threshold)

@torch.compiler.disable
@torch.no_grad()
def _nms3d_normal_pure(boxes: Tensor, scores: Tensor, iou_threshold: float) -> Tensor:
    """
    Standard 3D NMS pure PyTorch implementation for axis-aligned bounding boxes.
    It computes the exact 3D volumetric intersection over union (IoU).

    Args:
        boxes (Tensor): Axis-aligned predicted 3D bounding boxes of shape (N, 7), 
            format [x, y, z, size_x, size_y, size_z, yaw]. Note: The yaw value is ignored
            since boxes are assumed to be axis-aligned.
        scores (Tensor): Confidence scores for each box of shape (N,).
        iou_threshold (float): 3D volumetric IoU threshold for suppression.

    Returns:
        Tensor: Indices of the boxes to keep after NMS, shape (M,).
    """
    assert boxes.shape[1] == 7
    sorted_scores, order = scores.sort(0, descending=True)
    boxes = boxes[order]
    keep = []
    
    while boxes.size(0) > 0:
        idx = order[0]
        keep.append(idx)
        if boxes.size(0) == 1:
            break
        
        current_box = boxes[0:1]
        other_boxes = boxes[1:]
        
        curr_min = current_box[:, :3] - current_box[:, 3:6] / 2
        curr_max = current_box[:, :3] + current_box[:, 3:6] / 2
        
        other_min = other_boxes[:, :3] - other_boxes[:, 3:6] / 2
        other_max = other_boxes[:, :3] + other_boxes[:, 3:6] / 2
        
        inter_min = torch.maximum(curr_min, other_min)
        inter_max = torch.minimum(curr_max, other_max)
        inter_dims = (inter_max - inter_min).clamp(min=0)
        inter_vol = inter_dims[:, 0] * inter_dims[:, 1] * inter_dims[:, 2]
        
        curr_vol = current_box[:, 3] * current_box[:, 4] * current_box[:, 5]
        other_vol = other_boxes[:, 3] * other_boxes[:, 4] * other_boxes[:, 5]
        union_vol = curr_vol + other_vol - inter_vol
        ious = inter_vol / (union_vol + 1e-6)
        
        mask = ious < iou_threshold
        boxes = other_boxes[mask]
        order = order[1:][mask]
        
    if len(keep) == 0:
        return torch.tensor([], dtype=torch.long, device=scores.device)
    return torch.tensor(keep, dtype=torch.long, device=scores.device)

@torch.compiler.disable
@torch.no_grad()
def nms3d_axis_aligned(boxes: Tensor, scores: Tensor, iou_threshold: float) -> Tensor:
    """
    Standard 3D Non-Maximum Suppression (NMS) for axis-aligned 3D bounding boxes.
    Computes true 3D volumetric IoU. Delegates to compiled CUDA extension if 
    available and inputs are on GPU, otherwise falls back to a pure PyTorch implementation.

    Args:
        boxes (Tensor): Axis-aligned predicted 3D bounding boxes of shape (N, 7),
            format [x, y, z, size_x, size_y, size_z, yaw]. (Yaw is conceptually ignored).
        scores (Tensor): Confidence scores for each box of shape (N,).
        iou_threshold (float): 3D volumetric IoU threshold for suppression.

    Returns:
        Tensor: Indices of the boxes to keep after NMS, shape (M,).
    """
    if _ext is not None and boxes.is_cuda:
        # CUDA Implementation requires sorted boxes
        order = scores.sort(0, descending=True)[1]
        boxes_sorted = boxes[order].contiguous()
        
        keep = boxes.new_zeros(boxes.size(0), dtype=torch.long)
        num_out = boxes.new_zeros(size=(), dtype=torch.long)
        
        _ext.iou3d_nms3d_normal_forward(boxes_sorted, keep, num_out, float(iou_threshold))
        
        num = num_out.item()
        keep = keep[:num]
        
        # Map back to original indices
        return order[keep]
    else:
        return _nms3d_normal_pure(boxes, scores, iou_threshold)
