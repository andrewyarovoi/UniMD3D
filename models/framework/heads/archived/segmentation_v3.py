import torch
import torch.nn as nn
import torch.nn.functional as F

from UniMD3D.models.framework.heads.loss.sigmoid_focal import SigmoidFocalLoss
from UniMD3D.models.framework.heads.detection import Segmentor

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
                 hidden_dim: int = 64,
                 temperature: float = 0.05, 
                 min_temp: float = 0.01,
                 class_pred_loss = None):
        """
        Initialize the segmentation head.

        Args:
            input_dim: Dimension of the incoming point-wise feature vectors.
            embedding_dim: Dimension of the embedding space and label embeddings.
            hidden_dim: Hidden dimension for the Segmentor MLP.
            temperature: Initial temperature used to scale cosine similarity logits.
            min_temp: Minimum allowed temperature.
            class_pred_loss: Loss function for class prediction. Defaults to SigmoidFocalLoss.
        """
        super().__init__()
        self.segmentor = Segmentor(input_dim, embedding_dim, hidden_dim, temperature, min_temp)
        self.class_pred_loss = class_pred_loss if class_pred_loss is not None else SigmoidFocalLoss(alpha=0.25, gamma=2.0, reduction='sum')

    def forward(self, batch: dict) -> dict:
        """
        Compute per-point classification logits.
        """
        features = batch["features"]
        label_embs = batch["dataset_metadata"].semantic_label_embeddings

        # Compute class-wise logits
        logits = self.segmentor(features, label_embs) # (N, L)
        batch["segmentation"] = {"logits": logits}

        return batch

    def predict(self, batch: dict, return_probs: bool = False) -> dict:
        """
        Convert logits into discrete predictions or class probabilities.
        """
        logits = batch["segmentation"]["logits"]
        
        if return_probs:
            batch["segmentation"]["predictions"] = F.softmax(logits, dim=-1)
        else:
            batch["segmentation"]["predictions"] = torch.argmax(logits, dim=-1)
        
        # (N,) of 0-1 values indicating background probability
        max_probs = torch.max(F.sigmoid(logits), dim=-1).values
        batch["segmentation"]["background_prob"] = 1.0 - max_probs
        
        return batch

    def loss(self, batch: dict) -> dict:
        """
        Compute segmentation loss using class prediction loss.
        """
        # Extract relevant tensors from batch
        logits = batch["segmentation"]["logits"]
        metadata = batch["dataset_metadata"]
        targets, ignore_index = metadata.input_to_semantic_idx(batch["label"])
        
        num_classes = metadata.semantic_filter.valid_mask.sum().item() - 1 if metadata.semantic_filter is not None else metadata.labels.length
        targets = F.one_hot(targets.flatten(), num_classes=num_classes + 1).float()

        # Filter out ignored samples
        if (ignore_index is not None):
            targets = torch.cat((targets[:, :ignore_index], targets[:, ignore_index+1:]), dim=1)
        
        component_losses = {}
        class_pred_loss = self.class_pred_loss(logits, targets)
        
        # Scale loss by the number of positive points to avoid over-weighting background points
        num_positives = torch.clamp(targets.sum(), min=1.0)
        class_pred_loss = class_pred_loss / num_positives
        component_losses["pointwise_classification"] = class_pred_loss

        batch["segmentation"]["loss"] = class_pred_loss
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
        embedding_dim=512
    )

    for batch in dataloader:
        # Process one batch of data to test the classifier
        batch = vie(batch)
        print("Features shape: ", batch["features"].shape)
        print("Label embeddings shape: ", batch["dataset_metadata"].semantic_label_embeddings.shape)
        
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