import numpy as np
import torch

def pred_to_gt_format(boxes):
    """
    Converts predicted boxes from [x, y, z, w, l, h, alpha, class_id, score]
    to ground truth format [qx, qy, qz, qw, cx, cy, cz, w, l, h, class_label]
    """
    if boxes is None or len(boxes) == 0:
        if isinstance(boxes, torch.Tensor):
            return torch.zeros((0, 11), device=boxes.device, dtype=boxes.dtype)
        return np.zeros((0, 11))
    
    num_cols = boxes.shape[1]
    
    cx, cy, cz = boxes[:, 0], boxes[:, 1], boxes[:, 2]
    w, l, h = boxes[:, 3], boxes[:, 4], boxes[:, 5]
    
    if isinstance(boxes, torch.Tensor):
        alpha = boxes[:, 6] if num_cols > 6 else torch.zeros_like(cx)
        class_id = boxes[:, 7] if num_cols > 7 else torch.zeros_like(cx)
        
        qx = torch.zeros_like(alpha)
        qy = torch.zeros_like(alpha)
        qz = torch.sin(alpha / 2)
        qw = torch.cos(alpha / 2)
        
        gt_boxes = torch.stack([qx, qy, qz, qw, cx, cy, cz, w, l, h, class_id], dim=-1)
    else:
        alpha = boxes[:, 6] if num_cols > 6 else np.zeros_like(cx)
        class_id = boxes[:, 7] if num_cols > 7 else np.zeros_like(cx)
        
        qx = np.zeros_like(alpha)
        qy = np.zeros_like(alpha)
        qz = np.sin(alpha / 2)
        qw = np.cos(alpha / 2)
        
        gt_boxes = np.stack([qx, qy, qz, qw, cx, cy, cz, w, l, h, class_id], axis=-1)
        
    return gt_boxes

def gt_to_pred_format(boxes, score=1.0):
    """
    Converts ground truth format [qx, qy, qz, qw, cx, cy, cz, w, l, h, class_label]
    to predicted boxes format [x, y, z, w, l, h, alpha, class_id, score]
    """
    if boxes is None or len(boxes) == 0:
        if isinstance(boxes, torch.Tensor):
            return torch.zeros((0, 9), device=boxes.device, dtype=boxes.dtype)
        return np.zeros((0, 9))
    
    qx, qy, qz, qw = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    cx, cy, cz = boxes[:, 4], boxes[:, 5], boxes[:, 6]
    w, l, h = boxes[:, 7], boxes[:, 8], boxes[:, 9]
    class_id = boxes[:, 10]
    
    if isinstance(boxes, torch.Tensor):
        alpha = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        scores = torch.full_like(alpha, score)
        pred_boxes = torch.stack([cx, cy, cz, w, l, h, alpha, class_id, scores], dim=-1)
    else:
        alpha = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        scores = np.full_like(alpha, score)
        pred_boxes = np.stack([cx, cy, cz, w, l, h, alpha, class_id, scores], axis=-1)
        
    return pred_boxes
