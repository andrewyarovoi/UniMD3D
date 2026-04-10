import numpy as np
import torch

def _prepare_inputs(pred, target, ignore_index=None):
    """
    Normalizes shapes and filters ignore_index. 
    Keeps data on the original device and in the original library (Torch/Numpy).

    Args:
        pred: Predicted labels (Tensor or ndarray of shape (N,), (N, 1), or (N, C))
        target: Ground truth labels (Tensor or ndarray of shape (N,) or (N, 1))
        ignore_index: Label to ignore during evaluation (defaults to None)
    
    Returns:
        pred: Normalized predictions
        target: Normalized targets
        is_torch: Boolean indicating if inputs are Torch Tensors or NumPy ndarrays
    """
    # Pytorch
    if isinstance(pred, torch.Tensor):
        # Handle Shapes
        # (N, L) -> (N,) using Argmax
        if pred.ndim > 1 and pred.shape[-1] > 1:
            pred = pred.argmax(dim=-1)
        # (N, 1) -> (N,)
        if pred.ndim > 1 and pred.shape[-1] == 1:
            pred = pred.view(-1)
            
        if target.ndim > 1:
            target = target.view(-1)

        assert pred.shape == target.shape, "Prediction and target shapes do not match after flattening."

        # Filter ignore_index
        if ignore_index is not None:
            mask = target != ignore_index
            pred = pred[mask]
            target = target[mask]
            
        return pred, target, True

    # NumPy
    else:
        # Handle Shapes
        if pred.ndim > 1 and pred.shape[-1] > 1:
            pred = np.argmax(pred, axis=-1)
        if pred.ndim > 1 and pred.shape[-1] == 1:
            pred = pred.flatten()
            
        if target.ndim > 1:
            target = target.flatten()

        # Filter ignore_index
        if ignore_index is not None:
            mask = (target != ignore_index) & (target >= 0)
            pred = pred[mask]
            target = target[mask]
            
        return pred, target, False

def compute_confusion_matrix(pred, target, num_classes=None, ignore_index=None):
    """
    Computes the confusion matrix with rows corresponding to ground truth
    classes and columns corresponding to predicted classes.

    The confusion matrix entry at (i, j) represents the number of samples
    whose ground truth label is class i and whose predicted label is class j.
    Inputs are automatically normalized and filtered using `_prepare_inputs`.

    Args:
        pred: Predictions of shape (N,), (N, 1), or (N, C).
        target: Ground truth labels of shape (N,) or (N, 1).
        num_classes: Int (optional), total number of classes. If None,
                     the number of classes is inferred from the maximum
                     label value present in `pred` or `target`.
        ignore_index: Int (optional), label value to ignore when computing
                      the confusion matrix.

    Returns:
        conf_matrix: Matrix of shape (num_classes, num_classes) containing
                     counts per (ground truth, prediction) pair. The return
                     type matches the input backend (Tensor or ndarray).
    """
    pred, target, is_torch = _prepare_inputs(pred, target, ignore_index)

    if num_classes is None:
        if is_torch:
            num_classes = int(torch.max(torch.cat([pred, target]))) + 1
        else:
            num_classes = int(np.max(np.concatenate([pred, target]))) + 1
    
    if is_torch:
        if len(target) == 0:
            return torch.zeros((num_classes, num_classes), device=pred.device)
        unique_mapping = target * num_classes + pred
        counts = torch.bincount(unique_mapping, minlength=num_classes**2)
        return counts.view(num_classes, num_classes).float()
    else:
        if len(target) == 0:
            return np.zeros((num_classes, num_classes))
        unique_mapping = target * num_classes + pred
        counts = np.bincount(unique_mapping, minlength=num_classes**2)
        return counts.reshape(num_classes, num_classes).astype(float)

def compute_seg_stats(pred, target, num_classes=None, ignore_index=None):
    """
    Computes sufficient per-class statistics required for IoU and accuracy
    metrics from predictions and targets.

    Specifically, this function derives:
      - True positives per class.
      - Union counts per class (TP + FP + FN).
      - Ground truth counts per class (TP + FN).

    Args:
        pred: Predictions of shape (N,), (N, 1), or (N, C).
        target: Ground truth labels of shape (N,) or (N, 1).
        num_classes: Int (optional), total number of classes. If None,
                     inferred from the data.
        ignore_index: Int (optional), label value to ignore.

    Returns:
        intersection: Vector of shape (num_classes,) containing per-class
                      true positive counts.
        union: Vector of shape (num_classes,) containing per-class union
               counts (TP + FP + FN).
        target_counts: Vector of shape (num_classes,) containing per-class
                       ground truth counts (TP + FN).
    """
    cm = compute_confusion_matrix(pred, target, num_classes, ignore_index)

    if isinstance(cm, torch.Tensor):
        intersection = torch.diag(cm)
        row_sum = cm.sum(dim=1) # Ground Truth (Target Counts)
        col_sum = cm.sum(dim=0) # Predictions
        union = row_sum + col_sum - intersection
        return intersection, union, row_sum
    else:
        intersection = np.diag(cm)
        row_sum = cm.sum(axis=1)
        col_sum = cm.sum(axis=0)
        union = row_sum + col_sum - intersection
        return intersection, union, row_sum

def compute_miou(intersection, union):
    """
    Computes Mean Intersection over Union (mIoU) and per-class IoU from
    pre-aggregated intersection and union counts.

    Args:
        intersection: Vector of shape (num_classes,) containing per-class
                      true positive counts.
        union: Vector of shape (num_classes,) containing per-class union counts
               (TP + FP + FN).

    Returns:
        miou: Scalar (mean IoU over classes with non-zero union).
        per_class_iou: Vector of shape (num_classes,) containing IoU for each class.
                       Classes with zero union will be NaN.
    """
    if isinstance(intersection, torch.Tensor):
        # IoU = TP / Union
        iou = intersection / union
        miou = torch.nanmean(iou).item()
    else:
         # Suppress divide by zero warnings for numpy
        with np.errstate(divide='ignore', invalid='ignore'):
            iou = intersection / union
        miou = np.nanmean(iou)
    return miou, iou

def compute_accuracy(intersection, target_counts):
    """
    Computes overall accuracy and per-class accuracy from aggregated
    classification statistics.

    Overall accuracy is defined as the ratio of total correct predictions
    to total ground truth samples. Per-class accuracy is computed as the
    ratio of correct predictions to total ground truth samples for each class.

    Args:
        intersection: Vector of shape (num_classes,) containing per-class
                      correct prediction counts (true positives).
        target_counts: Vector of shape (num_classes,) containing per-class
                       ground truth counts (TP + FN).

    Returns:
        overall_acc: Scalar representing overall classification accuracy.
        avg_per_class_acc: Scalar representing mean per-class accuracy,
                           computed using NaN-mean to ignore classes with
                           zero ground truth samples.
        per_class_acc: Vector of shape (num_classes,) containing per-class
                       accuracy values. Classes with zero ground truth
                       samples will be NaN.
    """
    if isinstance(intersection, torch.Tensor):
        # Overall Accuracy = Sum(Correct) / Sum(All Targets)
        total_correct = intersection.sum()
        total_samples = target_counts.sum()
        overall_acc = total_correct / torch.maximum(total_samples, torch.tensor(1.0, device=total_samples.device))
        
        # Per Class Accuracy = Correct / Total GT
        class_acc = intersection / torch.maximum(target_counts, torch.tensor(1.0, device=target_counts.device))
        
        # If a class had 0 samples in GT, we might want to treat it as NaN for mean calculation
        # or 0.0 depending on preference. Here we stick to NaN-mean logic.
        avg_per_class_acc = torch.nanmean(class_acc)
        
        return overall_acc.item(), avg_per_class_acc.item(), class_acc
    else:
        total_correct = intersection.sum()
        total_samples = target_counts.sum()
        overall_acc = total_correct / max(total_samples, 1.0)
        
        with np.errstate(divide='ignore', invalid='ignore'):
            class_acc = intersection / target_counts
            
        avg_per_class_acc = np.nanmean(class_acc)
        return overall_acc, avg_per_class_acc, class_acc