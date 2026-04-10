import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class ClassificationHead(nn.Module):
    """
    Pointcloud-wise classification head using cosine similarity classification over learned label embeddings.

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
        Initialize the classification head.

        Args:
            input_dim: Dimension of the incoming point-wise feature vectors.
            embedding_dim: Dimension of the embedding space and label embeddings.
            temperature: Initial temperature used to scale cosine similarity logits.
                         Lower values sharpen the distribution.
            learn_temp: If True, replaces fixed temperature with a learnable scaling
                        parameter (`logit_scale`) constrained by `min_temp`.
            min_temp: Minimum allowed temperature when `learn_temp=True`
                      (enforced via a maximum logit scale).
            losses: A dictionary of loss functions to apply (default: {"cross_entropy": nn.CrossEntropyLoss()}).
            loss_weights: A dictionary mapping loss keys to their respective weights (default: 1.0 for all).
        """
        super().__init__()
        self.temperature = temperature
        self.learn_temp = learn_temp
        
        self.lin = nn.Linear(input_dim, embedding_dim)
        
        if losses is None:
            losses = {"cross_entropy": nn.CrossEntropyLoss()}
        
        if loss_weights is None:
            loss_weights = {key: 1.0 for key in losses.keys()}
        for key in losses.keys():
            if key not in loss_weights:
                print(f"Loss {key} not found in ClassificationHead.loss_weights. Defaulting to 1.0")
                loss_weights[key] = 1.0

        self.loss_weights = loss_weights
        self.losses = nn.ModuleDict(losses)

        if learn_temp:
            self.logit_scale = nn.Parameter(torch.ones([], dtype=torch.float32) * np.log(1.0 / temperature))
            self.max_scale = 1.0 / min_temp

    @torch.compiler.disable
    def _pool_features(self, point_scores: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """Aggregate per-point scores into per-sample averaged scores.

        Args:
            point_scores: Tensor[N, L] per-point scores.
            offsets: Tensor[B+1] start/end indices per sample.

        Returns:
            Tensor[B, L] averaged scores per sample.
        """
        # Calculate the number of points in each sample
        lengths = offsets[1:] - offsets[:-1]
        batch_size = lengths.shape[0]
        
        # Create an index mapping every point N to its batch index B
        # e.g., lengths=[2, 1] -> batch_indices=[0, 0, 1]
        batch_indices = torch.repeat_interleave(
            torch.arange(batch_size, device=point_scores.device), lengths
        )
        
        # Initialize output tensor
        num_labels = point_scores.shape[1]
        batch_scores = torch.zeros(
            (batch_size, num_labels), 
            dtype=point_scores.dtype, 
            device=point_scores.device
        )
        
        # Scatter add: Sum point scores into their respective batch rows
        batch_scores.index_add_(0, batch_indices, point_scores)

        # Divide by the number of points to get average score per class
        batch_scores /= lengths.unsqueeze(-1).float()
        return batch_scores        

    def forward(self, batch: dict) -> dict:
        """
        Compute pooled similarity logits per pointcloud.

        Projects input features into the embedding space and computes temperature-scaled
        cosine similarities against label embeddings, followed by pooling across points.

        Args:
            batch: Dictionary containing:
                - "features": Float Tensor of shape (N, input_dim), per-point features.
                - "point_offsets": Int Tensor of shape (B+1,), sample boundaries.
                - "dataset_metadata": DatasetMetadata object

        Returns:
            batch: The same dictionary with an added field:
                - batch["classification"]["logits"]: Float Tensor of shape (B, L),
                  cosine similarity scores scaled by temperature.
        """
        features = self.lin(batch["features"])  # (N, D)
        offsets = batch["point_offsets"]        # (B + 1)
        label_embs = batch["dataset_metadata"].labels.embeddings  # (L, D)

        # Compute Cosine Similarity Matrix
        features_norm = F.normalize(features.float(), p=2, dim=1, eps=1e-8)
        label_embs_norm = F.normalize(label_embs.float(), p=2, dim=1, eps=1e-8)
        
        # (N, D) @ (D, L) -> (N, L)
        point_logits = torch.mm(features_norm, label_embs_norm.t())

        # Pool point similarities and norms into per-sample scores
        logits = self._pool_features(point_logits, offsets)

        # Scale logits by temperature (learned or fixed)
        if self.learn_temp:
            logits = logits * torch.clamp(self.logit_scale.exp().float(), max=self.max_scale)
        else:
            logits = logits / self.temperature

        batch["classification"] = {"logits": logits}

        return batch

    def predict(self, batch: dict, return_probs: bool = False) -> dict:
        """
        Convert logits into discrete predictions or class probabilities.
        
        Args:
            batch: Dictionary containing:
                - batch["classification"]["logits"]: Tensor (B, L) from forward pass.
            return_probs: If True, stores softmax probabilities.
                          If False, stores argmax class indices.

        Returns:
            batch: The same dictionary with:
                - batch["classification"]["predictions"]:
                    * Tensor (B,) of class indices if return_probs=False
                    * Tensor (B, L) of probabilities if return_probs=True
        """
        logits = batch["classification"]["logits"]
        if return_probs:
            batch["classification"]["predictions"] = F.softmax(logits, dim=-1)
        else:
            batch["classification"]["predictions"] = torch.argmax(logits, dim=-1)
        
        return batch

    def loss(self, batch: dict) -> dict:
        """
        Compute classification loss using Cross-Entropy or other combined losses.

        The total loss is:
            loss = w_ce * CrossEntropy + ...

        Args:
            batch: Dictionary containing:
                - batch["classification"]["logits"]: Tensor (B, L), raw logits.
                - "label": Tensor, ground truth class indices.
                - "dataset_metadata": DatasetMetadata object

        Returns:
            batch: The same dictionary with:
                - batch["classification"]["loss"]: Scalar Tensor
                - batch["classification"]["component_losses"]: Dict with component losses e.g., "cross_entropy"
        """
        # Extract relevant tensors from batch
        logits = batch["classification"]["logits"]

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
        
        batch["classification"]["loss"] = loss
        batch["classification"]["component_losses"] = component_losses
        
        return batch
    
if __name__ == "__main__":
    print("Loading ModelNet Dataset...")
    from UniMD3D.config.datasets.individual.modelnet.default import modelnet_train_dataset as modelnet

    from torch.utils.data import DataLoader
    from UniMD3D.datasets.core.collate_fn import collate_fn
    dataloader = DataLoader(modelnet, collate_fn=collate_fn, batch_size=2, shuffle=False)
    
    from UniMD3D.models.framework.vie.version1 import VariedInputEncoder
    vie = VariedInputEncoder(
        field_dims=modelnet.field_dims, 
        model_dim=64, 
        output_dim=128, 
        num_heads=4, 
        dropout=0.1,
        use_transformer=True,
        chunk_size=None
    )

    classifier = ClassificationHead(
        input_dim=128,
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
        
        # 1. Run Forward to modify batch with logits
        batch = classifier(batch)
        logits = batch["classification"]["logits"]
        print("Logits shape:", logits.shape)

        # 2. Run Predict to modify batch with predictions
        batch = classifier.predict(batch)
        predictions = batch["classification"]["predictions"]
        print("Predictions: ", predictions.shape)
        
        batch = classifier.predict(batch, return_probs=True)
        predictions_probs = batch["classification"]["predictions"]
        print("Predictions with probs: ", predictions_probs.shape)
        
        # 3. Compute Loss to modify batch with loss
        batch = classifier.loss(batch)
        loss_val = batch["classification"]["loss"]
        print("Loss: ", loss_val)
        
        break