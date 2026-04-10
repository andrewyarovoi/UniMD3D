import torch
import torch.nn as nn
import spconv.pytorch as spconv
from timm.layers import DropPath

from UniMD3D.models.models.ptv3.blocks.batch_module import BatchModule
from UniMD3D.models.models.ptv3.blocks.mlp import MLP
from UniMD3D.models.models.ptv3.blocks.serialized_attention import SerializedAttention
from UniMD3D.models.models.ptv3.blocks.auto_dispatch import AutoDispatchContainer
from UniMD3D.models.models.ptv3.blocks.expansion import Expansion
from UniMD3D.models.models.ptv3.blocks.contraction import Contraction

class Block(BatchModule):
    """
    A Transformer Block for Point Transformer V3 (PTv3).

    This block implements a standard Transformer encoder architecture tailored for
    3D point clouds. It includes Conditional Positional Encoding (CPE), a
    Serialized Attention mechanism (efficient for sparse data), and a Feed-Forward
    Network (MLP), with residual connections and layer normalization.

    Args:
        feature_dim (int): The dimensionality of the input/output features.
        num_heads (int): Number of attention heads in the Serialized Attention.
        patch_size (int, optional): The patch size for serialization/attention grouping.
            Defaults to 48.
        mlp_ratio (float, optional): Expansion ratio for the hidden dimension in the MLP.
            Defaults to 4.0.
        qkv_bias (bool, optional): If True, adds a learnable bias to query, key, value.
            Defaults to True.
        attn_drop (float, optional): Dropout rate for the attention weights.
            Defaults to 0.0.
        proj_drop (float, optional): Dropout rate for the output of attention and MLP.
            Defaults to 0.0.
        drop_path (float, optional): Stochastic depth rate (drop path).
            Defaults to 0.0.
        norm_layer (nn.Module, optional): Normalization layer class.
            Defaults to ``nn.LayerNorm``.
        act_layer (nn.Module, optional): Activation function class.
            Defaults to ``nn.GELU``.
        pre_norm (bool, optional): If True, applies normalization before Attention/MLP
            (Pre-Norm architecture). If False, applies it after (Post-Norm).
            Defaults to True.
        order_index (int, optional): Index used to determine the serialization order.
            Defaults to 0.
        use_fast (bool, optional): If True, uses optimized kernels/implementations.
            Defaults to True.
        cpe_indice_key (str, optional): The unique key for the sparse convolution
            indices in the CPE block. Shared keys allow sharing indices across layers.
            Defaults to None.
    """
    def __init__(
        self,
        feature_dim,
        num_heads,
        patch_size=48,
        mlp_ratio=4.0,
        qkv_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        pre_norm=True,
        order_index=0,
        use_fast=True,
        cpe_indice_key=None,
        enable_amp=False,
        expansion_depth=0,
        expansion_drop_remainder=False,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.pre_norm = pre_norm
        self.enable_amp = enable_amp

        self.cpe = AutoDispatchContainer(
            spconv.SubMConv3d(
                feature_dim,
                feature_dim,
                kernel_size=3,
                bias=True,
                indice_key=cpe_indice_key,
            ),
            nn.Linear(feature_dim, feature_dim),
            norm_layer(feature_dim),
        )

        self.norm1 = AutoDispatchContainer(norm_layer(feature_dim))
        self.attn = SerializedAttention(
            feature_dim=feature_dim,
            patch_size=patch_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            order_index=order_index,
            use_fast=use_fast
        )
        self.norm2 = AutoDispatchContainer(norm_layer(feature_dim))
        self.mlp = AutoDispatchContainer(
            MLP(
                in_channels=feature_dim,
                hidden_channels=int(feature_dim * mlp_ratio),
                out_channels=feature_dim,
                act_layer=act_layer,
                drop=proj_drop,
            )
        )
        self.drop_path = AutoDispatchContainer(
            DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        )
        
        self.expansion = Expansion(
            max_depth=expansion_depth,
            patch_size=patch_size,
            drop_remainder=expansion_drop_remainder,
            order_index=order_index,
        ) if expansion_depth > 0 else nn.Identity()
        
        self.contraction = Contraction(feature_dim) if expansion_depth > 0 else nn.Identity()

    def forward(self, batch: dict):
        """
        Forward pass of the Transformer Block using a dictionary container.

        The processing flow is:
        1. Conditional Positional Encoding (CPE) with residual connection.
        2. Serialized Attention with residual connection (Pre/Post-Norm).
        3. Feed-Forward Network (MLP) with residual connection (Pre/Post-Norm).

        Args:
            batch (dict): A dictionary containing input data.
                Must contain the key ``'features'`` (torch.Tensor), representing the
                input node/point features. Other keys required by specific sub-modules
                (e.g., coordinate indices for CPE or Attention) must also be present
                and are passed through.

        Returns:
            dict: The input dictionary with updated ``'features'``.
        """
        shortcut = batch['features']
        batch = self.cpe(batch)
        batch['features'] = shortcut + batch['features']

        batch = self.expansion(batch)

        shortcut = batch['features']
        if self.pre_norm:
            batch = self.norm1(batch)
        
        with torch.autocast(device_type="cuda", enabled=self.enable_amp):
            batch = self.attn(batch)
        
        batch = self.drop_path(batch)
        batch['features'] = shortcut + batch['features']
        if not self.pre_norm:
            batch = self.norm1(batch)

        shortcut = batch['features']
        if self.pre_norm:
            batch = self.norm2(batch)
        with torch.autocast(device_type="cuda", enabled=self.enable_amp):
            batch = self.drop_path(self.mlp(batch))
        batch['features'] = shortcut + batch['features']
        if not self.pre_norm:
            batch = self.norm2(batch)
            
        batch = self.contraction(batch)
        return batch