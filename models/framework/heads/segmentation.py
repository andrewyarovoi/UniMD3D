import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from UniMD3D.models.framework.heads.loss.lovasz import LovaszLoss
# from UniMD3D.models.framework.heads.loss.focal import FocalLoss

class SegmentationHead(nn.Module):
    """
    Point-wise segmentation head using cosine similarity classification over learned label embeddings.

    This module projects per-point input features into a shared embedding space and computes
    temperature-scaled cosine similarities against class label embeddings to produce per-point logits.
    These logits can be used for prediction or combined losses during training.
    """
    def __init__(self, 
                 input_dim: int,
                 embedding_dim: int,
                 temperature: float = 0.05, 
                 learn_temp: bool = False,
                 min_temp: float = 0.01,
                 losses: dict = None,
                 loss_weights: dict = None):
        """
        Initialize the segmentation head.

        Args:
            input_dim: Dimension of the incoming point-wise feature vectors.
            embedding_dim: Dimension of the embedding space and label embeddings.
            temperature: Initial temperature used to scale cosine similarity logits.
                         Lower values sharpen the distribution.
            learn_temp: If True, replaces fixed temperature with a learnable scaling
                        parameter (`logit_scale`) constrained by `min_temp`.
            min_temp: Minimum allowed temperature when `learn_temp=True`
                      (enforced via a maximum logit scale).
            losses: A dictionary of loss functions to apply (default: cross_entropy and lovasz).
            loss_weights: A dictionary mapping loss keys to their respective weights (default: 1.0 for all).
        """
        super().__init__()
        self.temperature = temperature
        self.learn_temp = learn_temp
        
        self.lin = nn.Linear(input_dim, embedding_dim)
        
        if losses is None:
            losses = {
                # "focal": FocalLoss(gamma=2.0),
                "cross_entropy": nn.CrossEntropyLoss(),
                "lovasz": LovaszLoss(mode="multiclass")
            }
        
        if loss_weights is None:
            loss_weights = {key: 1.0 for key in losses.keys()}
        for key in losses.keys():
            if key not in loss_weights:
                print(f"Loss {key} not found in SegmentationHead.loss_weights. Defaulting to 1.0")
                loss_weights[key] = 1.0

        self.loss_weights = loss_weights
        self.losses = nn.ModuleDict(losses)

        if learn_temp:
            self.logit_scale = nn.Parameter(torch.ones([], dtype=torch.float32) * np.log(1.0 / temperature))
            self.max_scale = 1.0 / min_temp

    def forward(self, batch: dict) -> dict:
        """
        Compute per-point classification logits via cosine similarity.

        Projects input features into the embedding space and computes temperature-scaled
        cosine similarities against label embeddings.

        Args:
            batch: Dictionary containing:
                - "features": Float Tensor of shape (N, input_dim), per-point features.
                - "dataset_metadata": DatasetMetadata object

        Returns:
            batch: The same dictionary with an added field:
                - batch["segmentation"]["logits"]: Float Tensor of shape (N, L),
                  cosine similarity scores scaled by temperature.
        """
        features = self.lin(batch["features"])  # (N, D)
        label_embs = batch["dataset_metadata"].semantic_label_embeddings # (L, D)

        # Compute Cosine Similarity Matrix
        features_norm = F.normalize(features.float(), p=2, dim=1, eps=1e-8)
        label_embs_norm = F.normalize(label_embs.float(), p=2, dim=1, eps=1e-8)
        # (N, D) @ (D, L) -> (N, L)
        logits = torch.mm(features_norm, label_embs_norm.t())

        # Scale logits by temperature (learned or fixed)
        if self.learn_temp:
            logits = logits * torch.clamp(self.logit_scale.exp().float(), max=self.max_scale)
        else:
            logits = logits / self.temperature

        batch["segmentation"] = {"logits": logits}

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
        logits = batch["segmentation"]["logits"]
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
                - ["segmentation"]["logits"]: Tensor (N, L), raw logits.
                - "label": Tensor (N,), ground truth class indices.
                - "metadata": DatasetMetadata object

        Returns:
            batch: The same dictionary with:
                - batch["segmentation"]["loss"]: Scalar Tensor
                - batch["segmentation"]["component_losses"]: Dict with:
                    * "cross_entropy"
                    * "lovansz"
        """
        # Extract logits
        logits = batch["segmentation"]["logits"]
        
        # Extract targets and filter any ignore indices
        targets, ignore_index = batch["dataset_metadata"].input_to_semantic_idx(batch["label"])
        targets = targets.flatten()
        valid_mask = targets != ignore_index

        # If all samples are ignored, return zero loss (no gradient update)
        if not valid_mask.any():
            return logits.sum() * 0.0
        
        logits, targets = logits[valid_mask], targets[valid_mask]
        
        component_losses = {}
        loss = torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
        
        for loss_name, loss_fn in self.losses.items():
            l_val = loss_fn(logits, targets)
            component_losses[loss_name] = l_val
            weight = self.loss_weights[loss_name]
            loss += l_val * weight

        batch["segmentation"]["loss"] = loss
        batch["segmentation"]["component_losses"] = component_losses
        
        return batch
    
if __name__ == "__main__":
    from UniMD3D.config.datasets.in_domain.debug.debug import *
    
    from UniMD3D.models.framework.vie.version1 import VariedInputEncoder
    vie = VariedInputEncoder(
        field_dims=mixed_dataset.field_dims, 
        model_dim=32, 
        output_dim=64
    )

    segmenter = SegmentationHead(
        input_dim=64,
        embedding_dim=512,
        temperature=0.05,
        learn_temp=False,
        min_temp=0.01
    )

    for batch in dataloader:
        # Process one batch of data to test the classifier
        batch = vie(batch)
        print("Features shape: ", batch["features"].shape)
        print("Label embeddings shape: ", batch["dataset_metadata"].labels.embeddings.shape)
        
        # 1. Run Forward to modify batch with logits and confidence
        batch = segmenter(batch)
        logits = batch["segmentation"]["logits"]
        print("Logits shape:", logits.shape)

        # 2. Run Predict to modify batch with predictions
        batch = segmenter.predict(batch)
        predictions = batch["segmentation"]["predictions"]
        print("Predictions: ", predictions.shape)
        
        batch = segmenter.predict(batch, return_probs=True)
        predictions_probs = batch["segmentation"]["predictions"]
        print("Predictions with probs: ", predictions_probs.shape)
        
        # 3. Compute Loss to modify batch with loss
        batch = segmenter.loss(batch)
        loss_val = batch["segmentation"]["loss"]
        print("Loss: ", loss_val)
        
        break