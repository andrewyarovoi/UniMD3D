"""
Lovasz Loss
refer https://arxiv.org/abs/1705.08790

Adapted from code originally written by: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
"""

import torch
import torch.nn.functional as F
from torch.nn.modules.loss import _Loss

BINARY_MODE = "binary"
MULTICLASS_MODE = "multiclass"
MULTILABEL_MODE = "multilabel"

def _lovasz_grad(gt_sorted):
    """Compute gradient of the Lovasz extension w.r.t sorted errors
    See Alg. 1 in paper
    """
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def _lovasz_hinge_flat(logits, labels):
    """
    Binary Lovasz hinge loss for flat tensors
    logits: (N,)
    labels: (N,) in {0,1}
    """
    if logits.numel() == 0:
        return logits.sum() * 0.0

    signs = 2.0 * labels.float() - 1.0
    errors = 1.0 - logits * signs
    errors_sorted, perm = torch.sort(errors, descending=True)
    gt_sorted = labels[perm]
    grad = _lovasz_grad(gt_sorted)
    return torch.dot(F.relu(errors_sorted), grad)

def _lovasz_softmax_flat(probas, labels, classes="present"):
    """
    Multiclass Lovasz-Softmax for point clouds
    probas: (N, C)
    labels: (N,) in {0..C-1}
    """
    N, C = probas.shape
    losses = []

    class_to_sum = range(C) if classes in ["all", "present"] else classes

    for c in class_to_sum:
        fg = (labels == c).float()
        if classes == "present" and fg.sum() == 0:
            continue
        class_pred = probas[:, c]
        errors = (fg - class_pred).abs()
        errors_sorted, perm = torch.sort(errors, descending=True)
        fg_sorted = fg[perm]
        losses.append(torch.dot(errors_sorted, _lovasz_grad(fg_sorted)))

    if len(losses) == 0:
        return probas.sum() * 0.0
    return torch.stack(losses).mean()

def _lovasz_multilabel_flat(logits, labels):
    """
    Multilabel Lovasz loss (per class hinge, averaged)
    logits: (N, C) raw logits
    labels: (N, C) in {0,1}
    """
    N, C = logits.shape
    losses = []

    for c in range(C):
        logit_c = logits[:, c]
        label_c = labels[:, c]
        if label_c.sum() == 0:
            continue  # skip empty class
        losses.append(_lovasz_hinge_flat(logit_c, label_c))

    if len(losses) == 0:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()

class LovaszLoss(_Loss):
    """
    Lovasz loss for point clouds
    Supports:
      - binary
      - multiclass
      - multilabel
    """

    def __init__(self, mode, ignore_index=None, loss_weight=1.0):
        super().__init__()
        assert mode in {BINARY_MODE, MULTICLASS_MODE, MULTILABEL_MODE}
        self.mode = mode
        self.ignore_index = ignore_index
        self.loss_weight = loss_weight

    def forward(self, logits, labels):
        """
        logits:
          binary      -> (N,)
          multiclass  -> (N, C)
          multilabel  -> (N, C)
        labels:
          binary      -> (N,)
          multiclass  -> (N,)
          multilabel  -> (N, C)
        """

        if self.ignore_index is not None:
            valid = labels != self.ignore_index
            logits = logits[valid]
            labels = labels[valid]

        if self.mode == BINARY_MODE:
            return _lovasz_hinge_flat(logits, labels) * self.loss_weight

        elif self.mode == MULTICLASS_MODE:
            probas = logits.softmax(dim=1)
            return _lovasz_softmax_flat(probas, labels) * self.loss_weight

        elif self.mode == MULTILABEL_MODE:
            return _lovasz_multilabel_flat(logits, labels) * self.loss_weight

        else:
            raise ValueError(f"Unknown mode {self.mode}")