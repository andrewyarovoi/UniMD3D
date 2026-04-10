import torch
import spconv.pytorch as spconv
from UniMD3D.models.models.ptv3.serialization import encode

@torch.no_grad()
@torch.compiler.disable
def serialize(batch: dict, order="z", depth=None, shuffle_orders=False):
    """
    Computes serialization codes (e.g., Z-order/Hilbert curves) for point cloud grouping.

    This function assigns a spatial code to every point, sorts the points based on these
    codes, and generates mapping indices (`serialized_order` and `serialized_inverse`).
    This enables efficient spatially-local operations (like Serialized Attention) without
    expensive k-NN searches.

    Args:
        batch (dict): Dictionary containing:
            - ``'sample_indices'`` (Tensor, optional): Batch index for each point. If missing, generated from ``'point_counts'``.
            - ``'xyz'`` (Tensor): Point coordinates (N, 3).
            - ``'point_offsets'`` (Tensor): Batch offsets (needed for bit-length calculation).
            - ``'grid_size'`` (float, optional): Voxel size, required if ``'grid_coord'`` missing.
        order (str or list[str], optional): The serialization order type(s) to use 
            (e.g., "z", "hilbert"). Defaults to "z".
        depth (int, optional): The depth of the serialization tree (resolution).
            If None, calculated adaptively from grid coordinates. Defaults to None.
        shuffle_orders (bool, optional): If True, shuffles the list of computed orders.
            Used for data augmentation to prevent overfitting to one specific traversal.
            Defaults to False.

    Returns:
        dict: Updated batch with:
            - ``'serialized_code'``: The computed spatial codes (K, N).
            - ``'serialized_order'``: Indices to sort points by code (K, N).
            - ``'serialized_inverse'``: Indices to restore original order (K, N).
            - ``'serialized_depth'``: The depth used.
            - ``'grid_coord'``: Computed if it was missing.
    """
    assert "point_offsets" in batch, "point_offsets required for bit-length safety check"

    if "sample_indices" not in batch:
        counts = batch["point_counts"]
        batch['sample_indices'] = torch.arange(
            len(counts), 
            device=counts.device, 
            dtype=torch.long
        ).repeat_interleave(counts)

    if "grid_coord" not in batch:
        assert "grid_size" in batch and "xyz" in batch, \
            "Need 'grid_size' and 'xyz' to compute grid_coord"
        xyz = batch['xyz']
        batch["grid_coord"] = torch.div(xyz - xyz.min(0)[0], batch['grid_size'], rounding_mode="trunc").int()

    if depth is None:
        # Adaptive measure the depth of serialization cube (length = 2 ^ depth)
        depth = int(batch["grid_coord"].max()).bit_length()
    
    batch["serialized_depth"] = depth
    
    # Maximum bit length for serialization code is 63 (int64)
    assert depth * 3 + len(batch['point_offsets']).bit_length() <= 63
    # Here we follow OCNN and set the depth limitation to 16 (48bit) for the point position.
    # Although depth is limited to less than 16, we can encode a 655.36^3 (2^16 * 0.01) meter^3
    # cube with a grid size of 0.01 meter. We consider it is enough for the current stage.
    # We can unlock the limitation by optimizing the z-order encoding function if necessary.
    assert depth <= 16

    # The serialization codes are arranged as following structures:
    # [Order1 ([n]),
    #  Order2 ([n]),
    #   ...
    #  OrderN ([n])] (k, n)
    order = [order] if isinstance(order, str) else order
    code = [encode(batch["grid_coord"], batch["sample_indices"], depth, order=order_) for order_ in order]
    code = torch.stack(code)
    order = torch.argsort(code)
    inverse = torch.zeros_like(order).scatter_(
        dim=1,
        index=order,
        src=torch.arange(0, code.shape[1], device=order.device).repeat(code.shape[0], 1)
    )

    if shuffle_orders:
        perm = torch.randperm(code.shape[0])
        code = code[perm]
        order = order[perm]
        inverse = inverse[perm]

    batch["serialized_code"] = code
    batch["serialized_order"] = order
    batch["serialized_inverse"] = inverse

    return batch

def prepare_for_spconv(batch: dict, pad=96):
    """
    Converts point features into a SparseConvTensor for spconv blocks.

    Ensures that grid coordinates and sparse shapes are calculated, then constructs
    the spconv object required for sparse convolution layers.

    Args:
        batch (dict): Dictionary containing:
            - ``'features'``: Input features (N, C).
            - ``'sample_indices'``: Batch indices (N,).
            - ``'point_counts'``: Number of points per sample (needed for batch size).
            - ``'xyz'`` & ``'grid_size'`` (optional): Used to compute grid_coord if missing.
        pad (int, optional): Padding added to the sparse spatial shape to prevent
            boundary issues. Defaults to 96.

    Returns:
        dict: Updated batch with ``'sparse_conv_feat'`` (spconv.SparseConvTensor).
    """
    assert "features" in batch
    assert "sample_indices" in batch
    assert "point_counts" in batch, "point_counts required for batch size calculation"

    if "grid_coord" not in batch:
        with torch.no_grad():
            # If grid sampling is not conducted in data augments, be sure to add "grid_size" variable to your batch
            assert "grid_size" in batch and "xyz" in batch
            xyz = batch['xyz']
            batch["grid_coord"] = torch.div(xyz - xyz.min(0)[0], batch['grid_size'], rounding_mode="trunc").int()

    if "sparse_shape" not in batch:
        with torch.no_grad():
            batch["sparse_shape"] = torch.add(torch.max(batch["grid_coord"], dim=0).values, pad).tolist()

    sparse_conv_feat = spconv.SparseConvTensor(
        features=batch['features'],
        indices=torch.cat([batch["sample_indices"].unsqueeze(-1).int(), batch["grid_coord"].int()], dim=1).contiguous(),
        spatial_shape=batch["sparse_shape"],
        batch_size=len(batch['point_counts'])
    )
    batch["sparse_conv_feat"] = sparse_conv_feat
    return batch
