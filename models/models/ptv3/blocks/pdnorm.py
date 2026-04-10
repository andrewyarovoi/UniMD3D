import torch.nn as nn
from UniMD3D.models.models.ptv3.blocks.batch_module import BatchModule

class PDNorm(BatchModule):
    """
    Prompt-Driven Normalization (PDNorm).
    
    This layer decouples normalization statistics for different datasets (domains) 
    to prevent domain shift issues when training on multiple datasets simultaneously. 
    It can also apply adaptive affine transformations (modulation) based on context.

    Args:
        feature_dim (int): Size of feature dimension (channels).
        norm_layer (nn.Module): The normalization class to use (e.g., nn.BatchNorm1d, nn.LayerNorm).
        context_channels (int, optional): Number of channels in the context vector. Default: 256.
        dataset_names (tuple/list, optional): List of supported dataset names for decoupling. Required if decouple
            or adaptive set to True.
        decouple (bool, optional): If True, uses separate normalization layers for each dataset. Default: True.
        adaptive (bool, optional): If True, applies adaptive affine modulation based on context. Default: False.
    """
    def __init__(
        self,
        feature_dim,
        norm_layer,
        context_channels=256,
        dataset_names=[],
        decouple=False,
        adaptive=False,
    ):
        super().__init__()
        if (decouple or adaptive) and (dataset_names is None or len(dataset_names) <= 0):
            raise ValueError("PDNorm requires dataset_names to be set when decouple or adaptive is True.")
        self.decouple = decouple
        self.adaptive = adaptive
        
        if self.decouple:
            self.norm = nn.ModuleDict({
                name: norm_layer(feature_dim) for name in dataset_names
            })
        else:
            self.norm = norm_layer(feature_dim)
        if self.adaptive:
            self.modulation = nn.Sequential(
                nn.SiLU(), 
                nn.Linear(context_channels, 2 * feature_dim, bias=True)
            )

    def forward(self, batch):
        """
        Forward pass for PDNorm.

        Applies normalization to the input features, optionally switching normalization 
        parameters based on the dataset source (decoupling) and modulating features 
        using a context vector (adaptive).

        Args:
            batch (dict): Input dictionary containing at least:
                - "features" (Tensor): Input point features of shape (N, C).
                - "dataset_metadata" (DatasetMetadata): The metadata object natively containing the `name` of the dataset.
                - "dataset_context" (Tensor, optional): Context vector required if adaptive=True.

        Returns:
            batch: Batch with updated features
        """
        dataset_name = batch['dataset_metadata'].name
        
        if self.decouple:
            norm = self.norm[dataset_name]
        else:
            norm = self.norm
        batch["features"] = norm(batch["features"])

        if self.adaptive:
            shift, scale = self.modulation(batch['dataset_context']).view(1, -1).chunk(2, dim=1)
            batch["features"] = batch["features"] * (1.0 + scale) + shift
        return batch