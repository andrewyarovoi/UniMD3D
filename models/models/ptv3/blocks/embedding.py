from UniMD3D.models.models.ptv3.blocks.batch_module import BatchModule
from UniMD3D.models.models.ptv3.blocks.auto_dispatch import AutoDispatchContainer
import spconv.pytorch as spconv

class Embedding(BatchModule):
    """
    Initial embedding stem for the Point Transformer V3 architecture.

    Args:
        in_channels (int): Number of input feature channels.
        embed_channels (int): The target dimensionality for the feature embedding.
        norm_layer (nn.Module, optional): Normalization layer class (e.g., ``nn.BatchNorm1d`` 
            or ``nn.LayerNorm``). Defaults to None.
        act_layer (nn.Module, optional): Activation function class (e.g., ``nn.GELU``). 
            Defaults to None.
    """
    def __init__(
        self,
        in_channels,
        embed_channels,
        norm_layer=None,
        act_layer=None,
    ):
        super().__init__()
        self.stem = AutoDispatchContainer(
            conv=spconv.SubMConv3d(
                in_channels,
                embed_channels,
                kernel_size=5,
                padding=1,
                bias=False,
                indice_key="stem",
            )
        )
        if norm_layer is not None:
            self.stem.add(norm_layer(embed_channels), name="norm")
        if act_layer is not None:
            self.stem.add(act_layer(), name="act")

    def forward(self, batch: dict):
        """
        Forward pass to embed input features.

        Args:
            batch (dict): Input dictionary containing:
                - ``'sparse_conv_feat'`` (spconv.SparseConvTensor): The input sparse tensor,
                  typically created by ``prepare_for_spconv``. The ``AutoDispatchContainer``
                  will extract this automatically.

        Returns:
            dict: The batch dictionary with updated features in ``'sparse_conv_feat'``.
        """
        batch = self.stem(batch)
        return batch