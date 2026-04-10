import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SegmentationHead(nn.Module):
    """A neural network head for point cloud segmentation that projects input features into an embedding space,
    computes cosine similarities to label embeddings for per-point classification, and optionally incorporates
    feature L2-norms as confidence scores for enhanced loss computation and inference reliability when
    `use_confidence=True`. It operates on individual points without aggregation, suitable for tasks requiring
    per-point predictions in 3D point clouds.
    """
    def __init__(self, 
                 input_dim: int,
                 embedding_dim: int,
                 temperature: float = 0.05, 
                 learn_temp: bool = False,
                 min_temp: float = 0.01,
                 use_confidence: bool = False):
        """Initialize projection, temperature and confidence options.

        Args:
            input_dim: Dimension of input features.
            embedding_dim: Dimension of label embeddings.
            temperature: Initial temperature used to scale cosine logits.
            learn_temp: If True, temperature is learned (via `logit_scale`).
            min_temp: Minimum temperature allowed when learning.
            use_confidence: If True, uses feature norm as confidence in loss/pred.
        """
        super().__init__()
        self.temperature = temperature
        self.learn_temp = learn_temp
        self.use_confidence = use_confidence

        self.lin = nn.Linear(input_dim, embedding_dim)

        if learn_temp:
            self.logit_scale = nn.Parameter(torch.ones([], dtype=torch.float32) * np.log(1.0 / temperature))
            self.max_scale = 1.0 / min_temp

    def forward(self, batch: dict) -> dict:
        """Compute similarity logits and point-level L2 norms.

        Args:
            batch: Dictionary containing:
                - "features": Tensor[N, D] input features.
                - "dataset_metadata": DatasetMetadata object

        Appends to batch:
            - "segmentation": dict with:
                - "logits": Tensor[N, L] cosine similarity scores (temperature-scaled).
                - "conf_scores": Tensor[N] L2 norms of per-point features (or None).
        """
        features = self.lin(batch["features"])  # (N, D)
        label_embs = batch["dataset_metadata"].semantic_label_embeddings  # (L, D)

        # Compute per-point L2 norm (used as confidence when enabled)
        point_norms = torch.norm(features.float(), p=2, dim=1).clamp(min=1e-8)

        # Compute Cosine Similarity Matrix
        features_norm = features / point_norms.unsqueeze(1)
        label_embs_norm = F.normalize(label_embs.float(), p=2, dim=1, eps=1e-8)
        # (N, D) @ (D, L) -> (N, L)
        logits = torch.mm(features_norm, label_embs_norm.t())

        # Scale logits by temperature (learned or fixed)
        if self.learn_temp:
            logits = logits / torch.clamp(self.logit_scale.exp().float(), max=self.max_scale)
        else:
            logits = logits / self.temperature

        batch["segmentation"] = {
            "logits": logits,
            "conf_scores": point_norms if self.use_confidence else None
        }

        return batch

    def predict(self, batch: dict, return_probs: bool = False) -> dict:
        """Return predicted classes or probabilities from logits.

        Args:
            batch: Dictionary containing:
                - "segmentation": dict with:
                    - "logits": Tensor[N, L] output from forward pass.
            return_probs: If True, returns softmax probabilities; otherwise argmax indices.

        Appends to batch["segmentation"]:
            - "predictions": Tensor[N] class indices or Tensor[N, L] probabilities.
        """
        logits = batch["segmentation"]["logits"]
        if return_probs:
            batch["segmentation"]["predictions"] = F.softmax(logits, dim=-1)
        else:
            batch["segmentation"]["predictions"] = torch.argmax(logits, dim=-1)
        
        return batch

    def loss(self, batch: dict) -> dict:
        """Compute training loss (CrossEntropy or Confidence-Aware).

        Args:
            batch: Dictionary containing:
                - "segmentation": dict with:
                    - "logits": Tensor[N, L] unnormalized logits.
                    - "conf_scores": Tensor[N] confidence scores (or None).
                - "label": Tensor[N] ground truth labels.
                - "dataset_metadata": DatasetMetadata object
        
        Appends to batch["segmentation"]:
            - "loss": scalar Tensor.
        """
        # Extract relevant tensors from batch
        logits = batch["segmentation"]["logits"]
        conf_scores = batch["segmentation"]["conf_scores"]
        targets, ignore_index = batch["dataset_metadata"].input_to_semantic_idx(batch["label"])
        num_classes = batch["dataset_metadata"].labels.length

        if self.use_confidence:
            assert conf_scores is not None, "conf_scores must be provided when use_confidence=True."
            assert num_classes is not None, "num_classes must be provided when use_confidence=True."

        targets = targets.flatten()

        # Filter out ignored samples
        if (ignore_index is not None):
            valid_mask = targets != ignore_index

            # If all samples are ignored, return zero loss (no gradient update)
            if not valid_mask.any():
                return logits.sum() * 0.0
            
            logits, targets = logits[valid_mask], targets[valid_mask]
            if conf_scores is not None:
                conf_scores = conf_scores[valid_mask]

        # If not using confidence, return the mean cross_entropy loss
        if not self.use_confidence:
            loss = F.cross_entropy(logits, targets, reduction="mean")
        else:
            # --- Confidence-aware loss ---
            # Compute loss as L = (CE * c) - lambda * log(c) + beta * c^2
            #     - (CE * c): High Loss + High Norm -> High Penalty
            #     - (-lambda * log(c)): Reward High Norm, but countered by first term
            #     - (beta * c^2): Gravity term to prevent infinite norm growth
            ce_loss = F.cross_entropy(logits, targets, reduction="none")

            with torch.no_grad():
                num_labels = num_classes
                random_loss = ce_loss.new_tensor(num_labels).log()
                rand_conf = 0.2 # Desired confidence for random prediction
                l = random_loss * rand_conf / (1.0 - rand_conf * rand_conf)
                beta = l / 2 # Gravity term chosen to equalize at 1.0 for 100% accurate model

            loss = ce_loss * conf_scores - l * torch.log(conf_scores.float() + 1e-8) + beta * (conf_scores ** 2)
            loss = loss.mean()

        batch["segmentation"]["loss"] = loss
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
        min_temp=0.01,
        use_confidence=True
    )

    for batch in dataloader:
        # Process one batch of data to test the classifier
        batch = vie(batch)
        print("Features shape: ", batch["features"].shape)
        print("Label embeddings shape: ", batch["dataset_metadata"].semantic_label_embeddings.shape)
        
        # 1. Run Forward to modify batch with logits and confidence
        batch = segmenter(batch)
        logits = batch["segmentation"]["logits"]
        conf_scores = batch["segmentation"]["conf_scores"]
        print("Logits shape:", logits.shape)
        if conf_scores is not None:
            print("Confidence shape:", conf_scores.shape)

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