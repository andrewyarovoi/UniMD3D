import numpy as np
import torch

def compute_class_stats(pred, target, num_classes=None, ignore_index=None):
    """
    Computes per-class statistics required for accuracy metrics from predictions and targets.

    Args:
        pred: Predictions of shape (N,) or (N, 1).
        target: Ground truth labels of shape (N,) or (N, 1).
        num_classes: Int (optional), total number of classes. If None, inferred.
        ignore_index: Int (optional), label value to ignore.

    Returns:
        correct: Vector of shape (num_classes,) containing correct predictions per class.
        target_counts: Vector of shape (num_classes,) containing total ground truth per class.
    """
    # PyTorch
    if isinstance(pred, torch.Tensor):
        if pred.ndim > 1 and pred.shape[-1] == 1:
            pred = pred.view(-1)
        if target.ndim > 1:
            target = target.view(-1)

        if ignore_index is not None:
            mask = target != ignore_index
            pred = pred[mask]
            target = target[mask]
            
        if len(target) == 0:
             return torch.zeros(num_classes, device=pred.device), torch.zeros(num_classes, device=pred.device)

        if num_classes is None:
            num_classes = int(torch.max(torch.cat([pred, target]))) + 1
            
        unique_mapping = target * num_classes + pred
        counts = torch.bincount(unique_mapping, minlength=num_classes**2)
        cm = counts.view(num_classes, num_classes).float()
        
        correct = torch.diag(cm)
        target_counts = cm.sum(dim=1)
        return correct, target_counts
    
    # NumPy
    else:
        if pred.ndim > 1 and pred.shape[-1] == 1:
            pred = pred.flatten()
        if target.ndim > 1:
            target = target.flatten()

        if ignore_index is not None:
            mask = (target != ignore_index) & (target >= 0)
            pred = pred[mask]
            target = target[mask]
            
        if len(target) == 0:
             return np.zeros(num_classes), np.zeros(num_classes)

        if num_classes is None:
            num_classes = int(np.max(np.concatenate([pred, target]))) + 1
            
        unique_mapping = target * num_classes + pred
        counts = np.bincount(unique_mapping, minlength=num_classes**2)
        cm = counts.reshape(num_classes, num_classes).astype(float)
        
        correct = np.diag(cm)
        target_counts = cm.sum(axis=1)
        return correct, target_counts

def compute_accuracy(correct, target_counts):
    """
    Computes overall accuracy and per-class accuracy from classification statistics.

    Args:
        correct: Vector of shape (num_classes,) containing per-class correct prediction counts.
        target_counts: Vector of shape (num_classes,) containing per-class ground truth counts.

    Returns:
        overall_acc: Scalar representing overall classification accuracy.
        avg_per_class_acc: Scalar representing mean per-class accuracy.
        per_class_acc: Vector of shape (num_classes,) containing per-class accuracy values.
    """
    if isinstance(correct, torch.Tensor):
        total_correct = correct.sum()
        total_samples = target_counts.sum()
        
        overall_acc = total_correct / torch.maximum(total_samples, torch.tensor(1.0, device=total_samples.device))
        class_acc = correct / torch.maximum(target_counts, torch.tensor(1.0, device=target_counts.device))
        
        avg_per_class_acc = torch.nanmean(class_acc)
        return overall_acc.item(), avg_per_class_acc.item(), class_acc
    else:
        total_correct = correct.sum()
        total_samples = target_counts.sum()
        
        overall_acc = total_correct / max(total_samples, 1.0)
        with np.errstate(divide='ignore', invalid='ignore'):
            class_acc = correct / target_counts
            
        avg_per_class_acc = np.nanmean(class_acc)
        return overall_acc, avg_per_class_acc, class_acc
