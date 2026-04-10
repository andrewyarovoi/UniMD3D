import torch
import torch.nn as nn
import torch.nn.functional as F
from UniMD3D.models.models.ptv3.blocks.batch_module import BatchModule
from torch.nn.attention import sdpa_kernel, SDPBackend

class SerializedAttention(BatchModule):
    """
    Serialized Attention module for Point Transformer V3 (PTv3).

    This module implements an efficient self-attention mechanism for 3D point clouds.
    Instead of computing attention on the entire sparse cloud or using expensive k-NN 
    searches, it:
    1.  Serializes points (e.g., using a Hilbert curve or Z-order).
    2.  Pads the sequence to be divisible by a fixed `patch_size`.
    3.  Groups points into local patches.
    4.  Applies standard Scaled Dot-Product Attention (SDPA) within these patches.
    5.  Deserializes and removes padding to restore the original point order.

    Args:
        feature_dim (int): Input feature dimension. Must be divisible by `num_heads`.
        num_heads (int): Number of attention heads.
        patch_size (int): The size of the local patch window. The serialized sequence
            will be padded to ensure its length is a multiple of this value.
        qkv_bias (bool, optional): If True, adds bias to QKV projections. Defaults to True.
        attn_drop (float, optional): Dropout probability for attention weights. Defaults to 0.0.
        proj_drop (float, optional): Dropout probability for output projection. Defaults to 0.0.
        order_index (int, optional): Index to select the specific serialization order 
            from the precomputed `batch["serialized_order"]` list. Defaults to 0.
        use_fast (bool, optional): If True, enables `FLASH_ATTENTION` and `EFFICIENT_ATTENTION` 
            backends for SDPA. Defaults to True.
    """
    def __init__(
        self,
        feature_dim,
        num_heads,
        patch_size,
        qkv_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
        order_index=0,
        use_fast=True,
    ):
        super().__init__()
        assert feature_dim % num_heads == 0, "model_dim must be divisible by num_heads"
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = int(feature_dim / num_heads)
        self.order_index = order_index
        self.patch_size = patch_size
        self.attn_drop = attn_drop
        self.backend = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION] if use_fast else [SDPBackend.MATH]

        self.qkv = nn.Linear(feature_dim, feature_dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(feature_dim, feature_dim)
        self.proj_drop = nn.Dropout(proj_drop)
    
    @torch.no_grad()
    def compute_padding_and_inverse(self, batch):
        """
        Computes indices for padding variable-length point clouds to fixed patch sizes.

        Since PTv3 processes concatenated batches of point clouds, and the `patch_size` 
        must divide the sequence length for reshaping, this method calculates:
        1.  How many "ghost points" (padding) are needed for each sample in the batch.
        2.  Index maps to scatter original points to the padded sequence (`pad_indices`).
        3.  Index maps to gather valid points back from the padded sequence (`unpad_indices`).

        This result is cached in the `batch` dict to avoid re-computation if called 
        multiple times.

        Args:
            batch (dict): Dictionary containing:
                - ``'point_offsets'``: Tensor of shape (B,) indicating end indices of samples.
                - ``'point_counts'``: Tensor of shape (B,) indicating num points per sample.

        Returns:
            dict: The updated batch dictionary with:
                - ``'unpad_indices'``: Indices to map padded features back to original.
                - ``'pad_indices'``: Indices to map original features into padded layout.
        """
        if ("pad_indices" in batch):
            return batch
        
        offsets = batch['point_offsets'].int()
        counts = batch['point_counts'].int()
        P = self.patch_size
        device = offsets.device

        # Calculate the size of each sample rounded up to nearest  patch size
        padded_counts = (counts + P - 1) // P * P
        padded_offsets = F.pad(torch.cumsum(padded_counts, dim=0), (1, 0))

        N = offsets[-1]
        N_pad = padded_offsets[-1]

        batch_shifts = padded_offsets[:-1] - offsets[:-1]
        point_shifts = batch_shifts.repeat_interleave(counts)
        # This is the scatter map (padded_indices -> indices)
        unpad_indices = torch.arange(N, device=device) + point_shifts 

        batch_indices = torch.arange(len(counts), device=device).repeat_interleave(padded_counts)
        padded_arange = torch.arange(N_pad, device=device)
        local_indices = padded_arange - padded_offsets[batch_indices]
        is_ghost = local_indices >= counts[batch_indices]
        gather_shifts = batch_shifts[batch_indices] + (is_ghost * P)
        # This maps the indices to the padded indices (indices -> padded_indices)
        pad_indices = padded_arange - gather_shifts
        # We use modulo to efficiently resample from the valid range of the same sample
        # This means any indices outside the sample range are wrapped around to the same sample
        rel_indices = pad_indices - offsets[batch_indices]
        rel_indices = rel_indices % counts[batch_indices]
        pad_indices = offsets[batch_indices] + rel_indices

        batch["unpad_indices"] = unpad_indices
        batch["pad_indices"] = pad_indices
        return batch

    def forward(self, batch):
        """
        Forward pass of Serialized Attention.

        1.  Calls ``compute_padding_and_inverse`` to prepare indices.
        2.  Reorders input features based on the serialization order (e.g., Hilbert).
        3.  Pads the features to be divisible by ``patch_size``.
        4.  Computes Multi-Head Self-Attention on the patches.
        5.  Removes padding and restores the original point order.

        Args:
            batch (dict): Dictionary containing:
                - ``'features'``: Input features of shape (N, C).
                - ``'serialized_order'``: List of tensors defining sort orders.
                - ``'serialized_inverse'``: List of tensors defining inverse sort orders.
                - Plus keys required by ``compute_padding_and_inverse``.

        Returns:
            dict: The updated batch dictionary with updated ``'features'``.
        """
        H = self.num_heads
        P = self.patch_size
        C = self.feature_dim
        
        expansion_active = batch.get('expansion_active', False)

        if not expansion_active:
            # Compute pad_indices and unpad_indices if missing
            batch = self.compute_padding_and_inverse(batch)
    
            order = batch["serialized_order"][self.order_index][batch["pad_indices"]]
            inverse = batch["unpad_indices"][batch["serialized_inverse"][self.order_index]]
    
            # padding and reshape feat and batch for serialized point patch
            qkv = self.qkv(batch["features"])[order]
        else:
            qkv = self.qkv(batch["features"])

        # [-1, P, 3, H, C / H] -> [3, -1, H, P, C / H] -> 3 x [-1, H, P, C / H]
        q, k, v = qkv.view(-1, P, 3, H, self.head_dim).permute(2, 0, 3, 1, 4).unbind(dim=0)

        # Perform self-attention with backend selection
        dropout = self.attn_drop if self.training else 0.0
        with sdpa_kernel(self.backend):
            feat = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout)

        # Reshape back: [N_pad, C]
        feat = feat.transpose(1, 2).contiguous().reshape(-1, C)
        
        if not expansion_active:
            # Remove padded indices
            feat = feat[inverse]

        # Apply linear layer and dropout
        feat = self.proj_drop(self.proj(feat))
        
        batch['features'] = feat
        return batch
    
if __name__ == "__main__":
    # --- Test Configuration ---
    print("--- Starting Unit Tests ---")
    torch.manual_seed(42)
    
    # Parameters
    N1, N2 = 10, 5    # Two samples in the batch with different point counts
    dim = 32          # Feature dimension
    heads = 4
    patch = 4         # Patch size
    
    # Initialize Model
    model = SerializedAttention(
        feature_dim=dim, 
        num_heads=heads, 
        patch_size=patch, 
        use_fast=False # Use MATH backend for deterministic testing on CPU
    )
    model.eval()

    # --- 3. Mock Batch Data ---
    # Create valid inputs for two point clouds
    N_total = N1 + N2
    feats = torch.randn(N_total, dim)
    counts = torch.tensor([N1, N2], dtype=torch.long)
    offsets = F.pad(torch.cumsum(counts, dim=0), (1, 0)) # [0, 10, 15]

    # --- UPDATED: Mock Serialization indices (Reversed Order) ---
    # 1. Create a reversed range for the order (0..N-1 flipped)
    raw_order = torch.arange(N_total).flip(0)
    
    # 2. Calculate the inverse. Since order is a permutation, inverse is argsort.
    raw_inverse = torch.argsort(raw_order)

    # 3. Unsqueeze to shape (1, N) as required by the model
    serialized_order = raw_order.unsqueeze(0)     # Shape: [1, 15]
    serialized_inverse = raw_inverse.unsqueeze(0) # Shape: [1, 15]

    batch = {
        "features": feats,
        "point_offsets": offsets,
        "point_counts": counts,
        "serialized_order": serialized_order,
        "serialized_inverse": serialized_inverse
    }
    
    print(f"Serialized Order Shape: {serialized_order.shape}")
    print(f"Serialized Order (first 5): {serialized_order[0, :5]}")

    # --- 4. Test: compute_padding_and_inverse ---
    print("\nTesting 'compute_padding_and_inverse'...")
    
    batch = model.compute_padding_and_inverse(batch)
    
    # Verify Keys
    assert "pad_indices" in batch, "pad_indices missing from output"
    assert "unpad_indices" in batch, "unpad_indices missing from output"
    
    # Verify Shapes and Logic
    expected_padded_size = 20 # (10->12) + (5->8)
    
    pad_idx = batch["pad_indices"]
    unpad_idx = batch["unpad_indices"]
    
    print(f"Original Size: {feats.shape[0]}")
    print(f"Padded Size:   {pad_idx.shape[0]}")
    
    assert pad_idx.shape[0] == expected_padded_size, \
        f"Incorrect padded size. Expected {expected_padded_size}, got {pad_idx.shape[0]}"
    
    assert unpad_idx.shape[0] == N_total, \
        "Unpad indices should match original feature count."

    print("✔ compute_padding_and_inverse passed.")

    # --- 5. Test: forward ---
    print("\nTesting 'forward' pass...")
    
    # Create a fresh batch to ensure forward calls compute_padding internally
    batch_forward = {
        "features": feats.clone(),
        "point_offsets": offsets,
        "point_counts": counts,
        "serialized_order": serialized_order,
        "serialized_inverse": serialized_inverse
    }
    
    try:
        out_batch = model(batch_forward)
        out_feats = out_batch["features"]
        
        print(f"Input Shape:  {feats.shape}")
        print(f"Output Shape: {out_feats.shape}")
        
        assert out_feats.shape == feats.shape, "Output features shape mismatch"
        assert not torch.isnan(out_feats).any(), "Output contains NaNs"
        
        print("✔ Forward pass passed.")
        
    except Exception as e:
        print(f"✘ Forward pass failed: {e}")
        raise e

    print("\nAll tests completed successfully.")