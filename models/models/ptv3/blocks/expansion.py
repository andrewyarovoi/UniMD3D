import torch
from UniMD3D.models.models.ptv3.blocks.batch_module import BatchModule

class Expansion(BatchModule):
    """
    Expansion module for Point Transformer V3 (PTv3).
    
    This module expands the serialized point cloud by concatenating subsampled 
    resolutions (stride 2, 4, 8, etc. up to max_depth). It handles dropping or 
    padding remainders to ensure the padded patches are divisible by `patch_size`.
    """
    def __init__(self, max_depth, patch_size, drop_remainder, order_index=0):
        super().__init__()
        self.max_depth = max_depth
        self.patch_size = patch_size
        self.drop_remainder = drop_remainder
        self.order_index = order_index

    def forward(self, batch):
        """
        Forward pass for the Expansion module.
        
        Using fully vectorized tensor operations across both Depth (D) and Batch (B)
        dimensions, this efficiently extracts features at strided resolutions, handles
        `patch_size` bounds by dropping or padding remainders, and builds an 
        explicit mapping (`contraction_map`) from the original unordered points to 
        the expanded tensor sequence.
        
        Args:
            batch (dict): A dictionary containing:
                - `features` (torch.Tensor): Features of shape `(N, C)`.
                - `point_counts` (torch.Tensor): Points count per sample, shape `(B,)`.
                - `point_offsets` (torch.Tensor): Prefix sums of sizes, shape `(B + 1,)`.
                - `serialized_order` (List[torch.Tensor]): Serialized orderings.
                
        Returns:
            dict: The modified batch dictionary with:
                - Updated `features` tensor of shape `(N_expanded, C)`.
                - `contraction_map` tensor of shape `(N, max_depth + 1)` mapping Original
                  points -> `features` index.
                - `expansion_active` flag set to True.
        """
        if self.max_depth <= 0:
            return batch

        # Get batch properties
        N = batch['features'].shape[0]
        P = self.patch_size
        device = batch['features'].device
        counts = batch['point_counts']
        offsets = batch['point_offsets']

        # Contraction map marks valid source indices in the expanded tensor. (-1 = invalid)
        contraction_map = torch.full((N, self.max_depth + 1), -1, dtype=torch.long, device=device)
        
        with torch.no_grad():
            D_tensor = torch.arange(self.max_depth + 1, device=device)
            S_tensor = 2 ** D_tensor
    
            # Compute dynamic maximum depth per sample based on available point sequence size (ensures downsampled length >= patch_size)
            ratio = counts.float() / P
            max_d_s_limit = torch.where(counts >= P, torch.floor(torch.log2(ratio)).long(), torch.zeros_like(counts))
            D_s = torch.clamp(max_d_s_limit, max=self.max_depth)
    
            starts = offsets[:-1]
            global_order = batch['serialized_order'][self.order_index]
    
            # Mask identifying active combinations of batch instances and depths
            active_mask = D_tensor.unsqueeze(0) <= D_s.unsqueeze(1)
            valid_bd_indices = active_mask.nonzero()
            
            if valid_bd_indices.shape[0] == 0:
                return batch
                
            b_idx = valid_bd_indices[:, 0]
            d_idx = valid_bd_indices[:, 1]
            
            valid_counts = counts[b_idx]
            valid_starts = starts[b_idx]
            S_valid = S_tensor[d_idx]
            
            # Stride sub-sampling length calculation
            counts_d = (valid_counts + S_valid - 1) // S_valid
            
            if self.drop_remainder:
                padded_counts_d = (counts_d // P) * P
                d0_mask = (d_idx == 0) & (padded_counts_d == 0)
                padded_counts_d = torch.where(d0_mask, counts_d, padded_counts_d)
            else:
                padded_counts_d = ((counts_d + P - 1) // P) * P
                
            keep_mask = padded_counts_d > 0
            if not keep_mask.any():
                return batch
                
            b_keep = b_idx[keep_mask]
            d_keep = d_idx[keep_mask]
            counts_keep = valid_counts[keep_mask]
            starts_keep = valid_starts[keep_mask]
            S_keep = S_valid[keep_mask]
            counts_d_keep = counts_d[keep_mask]
            padded_counts_keep = padded_counts_d[keep_mask]
            
            V_keep = b_keep.shape[0]
            
            # Expand the subset combinations into the final mapped 1D tensor
            padded_offsets = torch.cat([torch.zeros(1, dtype=torch.long, device=device), torch.cumsum(padded_counts_keep, dim=0)])
            total_padded = padded_offsets[-1]
            
            segment_indices_pad = torch.arange(V_keep, device=device).repeat_interleave(padded_counts_keep)
            local_indices_pad = torch.arange(total_padded, device=device) - padded_offsets[segment_indices_pad]
            
            wrapped_local_indices = local_indices_pad % counts_d_keep[segment_indices_pad]
            global_indices = starts_keep[segment_indices_pad] + wrapped_local_indices * S_keep[segment_indices_pad]
            
            expanded_indices = global_order[global_indices]
            
            # Build explicit inverse-broadcasting routes for the Contraction module
            counts_offsets = torch.cat([torch.zeros(1, dtype=torch.long, device=device), torch.cumsum(counts_keep, dim=0)])
            total_counts = counts_offsets[-1]
            
            segment_indices_orig = torch.arange(V_keep, device=device).repeat_interleave(counts_keep)
            local_indices_orig = torch.arange(total_counts, device=device) - counts_offsets[segment_indices_orig]
            
            global_indices_orig = starts_keep[segment_indices_orig] + local_indices_orig
            actual_original_indices = global_order[global_indices_orig]
            
            actual_d = d_keep[segment_indices_orig]
            idx_in_F_d = local_indices_orig // S_keep[segment_indices_orig]
            
            if self.drop_remainder:
                # Safely discard values clamped outside of the dropped length bounds 
                max_idx = padded_counts_keep[segment_indices_orig] - 1
                idx_in_F_d = torch.clamp(idx_in_F_d, max=max_idx)
                
            out_indices = padded_offsets[segment_indices_orig] + idx_in_F_d
            contraction_map[actual_original_indices, actual_d] = out_indices
        
        batch['features'] = batch['features'][expanded_indices]
        batch['contraction_map'] = contraction_map
        batch['expansion_active'] = True
        
        return batch

if __name__ == "__main__":
    # Quick Unit Test
    print("Testing Expansion Module...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Mock Batch
    batch = {}
    N = 100
    C = 2
    batch['features'] = torch.arange(N, dtype=torch.float32, device=device).unsqueeze(1).repeat(1, C)
    batch['point_counts'] = torch.tensor([40, 60], dtype=torch.long, device=device)
    batch['point_offsets'] = torch.tensor([0, 40, 100], dtype=torch.long, device=device)
    batch['serialized_order'] = [torch.arange(N, device=device)] # simple identity for testing
    
    # P=8
    exp_mod = Expansion(max_depth=2, patch_size=8, drop_remainder=False)
    out_batch = exp_mod(batch)
    
    print("Expansion Active:", out_batch.get('expansion_active'))
    out_feats = out_batch['features'][:, 0]
    
    # Construct expected valid sequence
    # Sample 1 (Count 40, Offset 0)
    # Depth 0 (S=1): length 40. Padded 40 (multiple of 8).
    s1_d0 = torch.arange(0, 40)
    # Depth 1 (S=2): length 20 (0, 2..38). Padded to 24
    s1_d1 = torch.arange(0, 40, 2)
    s1_d1 = torch.cat([s1_d1, s1_d1[:4]])
    # Depth 2 (S=4): length 10 (0, 4..36). Padded to 16
    s1_d2 = torch.arange(0, 40, 4)
    s1_d2 = torch.cat([s1_d2, s1_d2[:6]])
    
    # Sample 2 (Count 60, Offset 40)
    # Depth 0 (S=1): length 60. Padded to 64
    s2_d0 = torch.arange(40, 100)
    s2_d0 = torch.cat([s2_d0, s2_d0[:4]])
    # Depth 1 (S=2): length 30 (40, 42..98). Padded to 32
    s2_d1 = torch.arange(40, 100, 2)
    s2_d1 = torch.cat([s2_d1, s2_d1[:2]])
    # Depth 2 (S=4): length 15 (40, 44..96). Padded to 16
    s2_d2 = torch.arange(40, 100, 4)
    s2_d2 = torch.cat([s2_d2, s2_d2[:1]])
    
    expected_indices = torch.cat([s1_d0, s1_d1, s1_d2, s2_d0, s2_d1, s2_d2]).to(device).float()
    
    # Check computed values match expected values
    if not torch.allclose(out_feats, expected_indices):
        print("Mismatched!")
        for i in range(len(out_feats)):
            if out_feats[i] != expected_indices[i]:
                print(f"Index {i}: Expected {expected_indices[i].item()}, got {out_feats[i].item()}")
        assert False, "Output features didn't match the manually derived sequence."
    
    # Verify some contraction_map items
    cmap = out_batch['contraction_map']
    
    # For point 5 in sample 1
    # Depth 0 output is simply the matching element in s1_d0 (which is index 5).
    assert cmap[5, 0] == 5
    # Depth 1: index in s1_d1 should be 5 // 2 = 2. 
    # Base out index for s1_d1 is 40. Total = 42.
    assert cmap[5, 1] == 42
    # Depth 2: index in s1_d2 should be 5 // 4 = 1.
    # Base out index for s1_d2 is 40 + 24 = 64. Total = 65.
    assert cmap[5, 2] == 65

    # For point 99 in sample 2 (which is relative point 59 in its sample).
    # Base out index for s2_d0 is 40 + 24 + 16 = 80.
    assert cmap[99, 0] == 80 + 59
    # Depth 1: index is 59 // 2 = 29. Base out index is 80 + 64 = 144
    assert cmap[99, 1] == 144 + 29
    # Depth 2: index is 59 // 4 = 14. Base out index is 144 + 32 = 176
    assert cmap[99, 2] == 176 + 14
    print("All precise value and contraction map tests passed!")

    print("\nTesting drop_remainder=True...")
    # Recreate mock batch due to in-place modifications
    batch = {}
    batch['features'] = torch.arange(N, dtype=torch.float32, device=device).unsqueeze(1).repeat(1, C)
    batch['point_counts'] = torch.tensor([40, 60], dtype=torch.long, device=device)
    batch['point_offsets'] = torch.tensor([0, 40, 100], dtype=torch.long, device=device)
    batch['serialized_order'] = [torch.arange(N, device=device)]
    
    exp_mod_drop = Expansion(max_depth=2, patch_size=8, drop_remainder=True)
    out_batch_drop = exp_mod_drop(batch)
    out_feats_drop = out_batch_drop['features'][:, 0]
    
    # Construct expected valid sequence for drop_remainder
    # Sample 1 (count 40, offset 40)
    s1_d0_drop = torch.arange(0, 40)
    # d1: 16 (since 20 // 8 * 8 = 16)
    s1_d1_drop = torch.arange(0, 40, 2)[:16]
    # d2: 8 (since 10 // 8 * 8 = 8)
    s1_d2_drop = torch.arange(0, 40, 4)[:8]
    
    # Sample 2 (count 60, offset 100 -> start 40)
    # d0: 56 (since 60 // 8 * 8 = 56)
    s2_d0_drop = torch.arange(40, 100)[:56]
    # d1: 24 (since 30 // 8 * 8 = 24)
    s2_d1_drop = torch.arange(40, 100, 2)[:24]
    # d2: 8 (since 15 // 8 * 8 = 8)
    s2_d2_drop = torch.arange(40, 100, 4)[:8]
    
    expected_indices_drop = torch.cat([s1_d0_drop, s1_d1_drop, s1_d2_drop, s2_d0_drop, s2_d1_drop, s2_d2_drop]).to(device).float()
    
    if not torch.allclose(out_feats_drop, expected_indices_drop):
        print("Mismatched drop_remainder=True!")
        for i in range(len(out_feats_drop)):
            if out_feats_drop[i] != expected_indices_drop[i]:
                print(f"Index {i}: Expected {expected_indices_drop[i].item()}, got {out_feats_drop[i].item()}")
        assert False, "Output features didn't match the drop_remainder=True sequence."
    
    cmap_drop = out_batch_drop['contraction_map']
    
    # point 5 in sample 1
    assert cmap_drop[5, 0] == 5 # s1_d0
    # s1_d1 (len 16). 5//2 = 2. out_base = 40.
    assert cmap_drop[5, 1] == 42
    
    # point 39 in sample 1. 
    assert cmap_drop[39, 0] == 39 # s1_d0
    # s1_d1 (len 16). 39//2 = 19. Modulo clamping -> 15! out_base = 40. 40 + 15 = 55.
    assert cmap_drop[39, 1] == 55
    
    print("All precise value and contraction map tests passed for drop_remainder=True!")