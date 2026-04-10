import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

from UniMD3D.models.framework.heads.loss.lovasz import LovaszLoss

class SegmentationHead(nn.Module):
    """
    Point-wise segmentation head that directly predicts class logits (with linear layer). Used as baseline.
    """
    def __init__(self, 
                 input_dim: int,
                 num_classes: int,
                 class_name_mappings: Dict[str, torch.Tensor] | None = None,
                 cross_entropy_weight: float = 1.0,
                 lovasz_weight: float = 1.0):
        """
        Initialize the segmentation head.

        Args:
            input_dim: Dimension of the incoming point-wise feature vectors.
            num_classes: Number of output classes.
            cross_entropy_weight: Weight applied to the cross-entropy loss term.
            lovasz_weight: Weight applied to the Lovasz-Softmax loss term.
        """
        super().__init__()
        self.cross_entropy_weight = cross_entropy_weight
        self.lovasz_weight = lovasz_weight

        # Register mappings as buffers so they move to device automatically
        self.using_mappings = class_name_mappings is not None
        if self.using_mappings:
            self.mapping_keys = []
            for name, tensor in class_name_mappings.items():
                self.register_buffer(f"cm_{name}", tensor)
                self.mapping_keys.append(name)
        
        self.lin = nn.Linear(input_dim, num_classes)
        self.lovasz = LovaszLoss(mode="multiclass")

    def _get_mapping(self, dataset_name: str) -> torch.Tensor:
        if not self.using_mappings:
            raise ValueError(f"Attempted to retrieve class name mappings, but none were provided.")
        attribute_name =  f"cm_{dataset_name}"
        if not hasattr(self, attribute_name):
            raise ValueError(f"No mapping found for dataset: {dataset_name}")
        return getattr(self, attribute_name)

    def forward(self, batch: dict) -> dict:
        """
        Compute per-point classification logits via linear projection.

        Args:
            batch: Dictionary containing:
                - "features": Float Tensor of shape (N, input_dim), per-point features.

        Returns:
            batch: The same dictionary with an added field:
                - batch["segmentation"]["logits"]: Float Tensor of shape (N, L), raw logits.
        """
        logits = self.lin(batch["features"])  # (N, num_classes)

        batch["segmentation"] = {
            "logits": logits
        }

        return batch

    def predict(self, batch: dict, return_probs: bool = False) -> dict:
        """
        Convert logits into discrete predictions or class probabilities.
        Args:
            batch: Dictionary containing:
                - "segmentation"]["logits"]: Tensor (N, L) from forward pass.
            return_probs: If True, stores softmax probabilities.
                          If False, stores argmax class indices.

        Returns:
            batch: The same dictionary with:
                - batch["segmentation"]["predictions"]:
                    * Tensor (N,) of class indices if return_probs=False
                    * Tensor (N, L) of probabilities if return_probs=True
        """
        assert "dataset_metadata" in batch, "Dataset metadata not found in batch."
    
        logits = batch["segmentation"]["logits"]

        # Select only the logits corresponding to the current dataset's classes
        if self.using_mappings:
            mapping = self._get_mapping(batch["dataset_metadata"].name)
            logits = logits[:, mapping]
            
        if return_probs:
            batch["segmentation"]["predictions"] = F.softmax(logits, dim=-1)
        else:
            batch["segmentation"]["predictions"] = torch.argmax(logits, dim=-1)
        
        return batch

    def loss(self, batch: dict) -> dict:
        """
        Compute segmentation loss using Cross-Entropy and Lovasz-Softmax.

        The total loss is:
            loss = w_ce * CrossEntropy + w_lovasz * LovaszSoftmax

        Args:
            batch: Dictionary containing:
                - "segmentation"]["logits"]: Tensor (N, L), raw logits.
                - "label": Tensor (N,), ground truth class indices.
                - "dataset_metadata": DatasetMetadata object

        Returns:
            batch: The same dictionary with:
                - batch["segmentation"]["loss"]: Scalar Tensor
                - batch["segmentation"]["component_losses"]: Dict with:
                    * "cross_entropy"
                    * "lovansz"
        """
        assert "dataset_metadata" in batch, "Dataset metadata not found in batch."

        # Extract relevant tensors from batch
        logits = batch["segmentation"]["logits"]
        targets, ignore_index = batch["dataset_metadata"].input_to_semantic_idx(batch["label"])

        targets = targets.flatten()

        # Filter out ignored samples
        if (ignore_index is not None):
            valid_mask = targets != ignore_index

            # If all samples are ignored, return zero loss (no gradient update)
            if not valid_mask.any():
                return logits.sum() * 0.0
            
            logits, targets = logits[valid_mask], targets[valid_mask]

        # Perform dataset specific mappings to the combined class indices
        if self.using_mappings:
            dataset_mapping = self._get_mapping(batch["dataset_metadata"].name)
            targets = dataset_mapping[targets]
        
        component_losses = {}
        ce_loss = F.cross_entropy(logits, targets, reduction="mean")
        component_losses["cross_entropy"] = ce_loss
        lovansz_loss = self.lovasz(logits, targets)
        component_losses["lovansz"] = lovansz_loss
        loss = ce_loss * self.cross_entropy_weight + lovansz_loss * self.lovasz_weight

        batch["segmentation"]["loss"] = loss
        batch["segmentation"]["component_losses"] = component_losses
        return batch