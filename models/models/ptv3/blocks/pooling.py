import math
import torch
import torch.nn as nn
import torch_scatter

from UniMD3D.models.models.ptv3.blocks.batch_module import BatchModule
from UniMD3D.models.models.ptv3.blocks.auto_dispatch import AutoDispatchContainer
from UniMD3D.models.models.ptv3.utils.helpers import prepare_for_spconv

class SerializedPooling(BatchModule):
    """
    Downsamples a point cloud by aggregating points within coarser spatial voxels.

    Instead of using k-NN or radius search, this module leverages the hierarchical 
    property of spatial curves (like Z-order or Hilbert curves). By bit-shifting 
    the serialization codes, it efficiently maps points from fine-grained voxels 
    to coarser parent voxels (effectively simulating Octree pooling).

    The features of points falling into the same coarse voxel are aggregated 
    (Max/Sum/Mean) using efficient CSR scattering.

    Args:
        in_channels (int): Input feature dimension.
        out_channels (int): Output feature dimension.
        stride (int, optional): The downsampling factor. Must be a power of 2 (2, 4, 8...).
            This corresponds to moving up levels in the spatial tree. Defaults to 2.
        norm_layer (nn.Module, optional): Normalization layer class. Defaults to None.
        act_layer (nn.Module, optional): Activation layer class. Defaults to None.
        reduce (str, optional): Aggregation method: 'max', 'sum', 'mean', or 'min'. 
            Defaults to "max".
        shuffle_orders (bool, optional): If True, shuffles the serialization orders 
            in the new batch for robustness. Defaults to True.
        traceable (bool, optional): If True, stores the input batch (``pooling_parent``) 
            and the mapping indices (``pooling_inverse``) in the output. 
            Required for Unpooling layers (U-Net style). Defaults to True.
    """
    def __init__(
        self,
        in_channels,
        out_channels,
        stride=2,
        norm_layer=None,
        act_layer=None,
        reduce="max",
        shuffle_orders=True,
        traceable=True,  # record parent and cluster
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        assert stride == 2 ** (math.ceil(stride) - 1).bit_length()  # 2, 4, 8
        assert reduce in ["sum", "mean", "min", "max"]

        # TODO: add support to grid pool (any stride)
        self.stride = stride
        self.reduce = reduce
        self.shuffle_orders = shuffle_orders
        self.traceable = traceable

        self.proj = nn.Linear(in_channels, out_channels)
        self.norm = None
        if norm_layer is not None:
            self.norm = AutoDispatchContainer(norm_layer(out_channels))
        self.act = None
        if act_layer is not None:
            self.act = AutoDispatchContainer(act_layer())

    def forward(self, batch):
        """
        Forward pass for serialized pooling.

        1.  Calculates `pooling_depth` (how many bits to shift).
        2.  Shifts serialization codes to merge spatially adjacent points.
        3.  Groups points by unique shifted codes.
        4.  Aggregates features using `segment_csr`.
        5.  Constructs a new batch dictionary for the downsampled cloud.

        Args:
            batch (dict): Input batch containing:
                - ``'serialized_code'``: Spatial hash codes (K, N).
                - ``'features'``: Input features (N, C_in).
                - ``'xyz'``, ``'grid_coord'``: Coordinates.

        Returns:
            dict: A new batch dictionary representing the downsampled point cloud.
                Includes ``'pooling_parent'`` and ``'pooling_inverse'`` if traceable.
        """
        pooling_depth = (math.ceil(self.stride) - 1).bit_length()
        assert {
            "serialized_code",
            "serialized_order",
            "serialized_inverse",
            "serialized_depth",
        }.issubset(
            batch.keys()
        ), "Run point.serialization() point cloud before SerializedPooling"

        if pooling_depth > batch["serialized_depth"]:
            pooling_depth = 0

        code = batch["serialized_code"] >> pooling_depth * 3
        _, cluster, counts = torch.unique(
            code[0],
            sorted=True,
            return_inverse=True,
            return_counts=True,
        )
        # indices of point sorted by cluster, for torch_scatter.segment_csr
        _, indices = torch.sort(cluster)
        # index pointer for sorted point, for torch_scatter.segment_csr
        idx_ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, dim=0)])
        # head_indices of each cluster, for reduce attr e.g. code, batch
        head_indices = indices[idx_ptr[:-1]]
        # generate down code, order, inverse
        code = code[:, head_indices]
        order = torch.argsort(code)

        inverse = torch.zeros_like(order).scatter_(
            dim=1,
            index=order,
            src=torch.arange(0, code.shape[1], device=order.device).repeat(
                code.shape[0], 1
            ),
        )

        if self.shuffle_orders:
            perm = torch.randperm(code.shape[0])
            code = code[perm]
            order = order[perm]
            inverse = inverse[perm]

        # collect information
        new_batch = dict(
            dataset_metadata=batch['dataset_metadata'],
            features=torch_scatter.segment_csr(
                self.proj(batch['features'])[indices], idx_ptr, reduce=self.reduce
            ),
            xyz=torch_scatter.segment_csr(
                batch['xyz'][indices], idx_ptr, reduce="mean"
            ),
            grid_coord=batch['grid_coord'][head_indices] >> pooling_depth,
            serialized_code=code,
            serialized_order=order,
            serialized_inverse=inverse,
            serialized_depth=batch['serialized_depth'] - pooling_depth,
            sample_indices=batch['sample_indices'][head_indices],
        )

        # re-calculate batch information
        new_batch['point_counts'] = torch.bincount(new_batch['sample_indices'], minlength=batch['point_counts'].shape[0])
        new_batch['point_offsets'] = torch.nn.functional.pad(torch.cumsum(new_batch['point_counts'], dim=0), (1, 0))

        if 'grid_size' in batch:
            new_batch['grid_size'] = batch['grid_size']

        if "dataset_context" in batch:
            new_batch["dataset_context"] = batch['dataset_context']

        if self.traceable:
            new_batch["pooling_inverse"] = cluster
            new_batch["pooling_parent"] = batch
        if self.norm is not None:
            new_batch = self.norm(new_batch)
        if self.act is not None:
            new_batch = self.act(new_batch)
        new_batch = prepare_for_spconv(new_batch)
        return new_batch

class SerializedUnpooling(BatchModule):
    """
    Upsamples a point cloud by restoring features to the parent resolution (U-Net style).

    This module performs the inverse operation of ``SerializedPooling``. It takes the
    current (coarse) features and broadcasts them back to the original (fine) 
    resolution using the stored ``pooling_inverse`` map. It then combines these 
    with the skip-connection features from the parent layer.

    Args:
        in_channels (int): Feature dimension of the current (coarse) input.
        skip_channels (int): Feature dimension of the skip connection (high-res parent).
        out_channels (int): Output feature dimension.
        norm_layer (nn.Module, optional): Normalization layer class. Defaults to None.
        act_layer (nn.Module, optional): Activation layer class. Defaults to None.
        traceable (bool, optional): If True, stores the input batch as a parent 
            for potentially higher levels (rarely used in standard U-Nets). 
            Defaults to False.
    """
    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        norm_layer=None,
        act_layer=None,
        traceable=False,  # record parent and cluster
    ):
        super().__init__()
        self.proj = AutoDispatchContainer(nn.Linear(in_channels, out_channels))
        self.proj_skip = AutoDispatchContainer(nn.Linear(skip_channels, out_channels))

        if norm_layer is not None:
            self.proj.add(norm_layer(out_channels))
            self.proj_skip.add(norm_layer(out_channels))

        if act_layer is not None:
            self.proj.add(act_layer())
            self.proj_skip.add(act_layer())

        self.traceable = traceable

    def forward(self, batch):
        """
        Forward pass for serialized unpooling.

        1.  Retrieves ``pooling_parent`` (high-res skip connection) and 
            ``pooling_inverse`` (mapping) from the input batch.
        2.  Projects the current coarse features.
        3.  Projects the skip-connection features.
        4.  Broadcasts coarse features to fine points: `coarse_feat[inverse_map]`.
        5.  Adds broadcasted features to the skip-connection features.

        Args:
            batch (dict): Input batch (coarse resolution). Must contain:
                - ``'pooling_parent'``: The dictionary of the high-res layer.
                - ``'pooling_inverse'``: Indices mapping fine points to coarse points.
                - ``'features'``: Coarse features.

        Returns:
            dict: The restored ``parent`` batch with updated features (sum of skip + upsampled).
        """
        assert "pooling_parent" in batch
        assert "pooling_inverse" in batch
        parent = batch.pop("pooling_parent")
        inverse = batch.pop("pooling_inverse")
        batch = self.proj(batch)
        parent = self.proj_skip(parent)
        parent['features'] = parent['features'] + batch['features'][inverse]

        if self.traceable:
            parent["unpooling_parent"] = batch
        return parent