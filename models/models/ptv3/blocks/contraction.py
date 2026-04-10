import torch
import torch.nn as nn
from UniMD3D.models.models.ptv3.blocks.batch_module import BatchModule

class Contraction(BatchModule):
    """
    Contraction module for Point Transformer V3 (PTv3).
    
    This module undoes the expansion by gathering multi-resolution features using the
    `contraction_map` stored in the batch. It applies a Shared Gated Linear Unit 
    to reduce the features across resolutions back to the original point cloud size.
    """
    def __init__(self, feature_dim):
        super().__init__()
        self.glu_proj = nn.Linear(feature_dim, feature_dim * 2)

    def forward(self, batch):
        """
        Forward pass for the Contraction module.
        
        Reconstructs the multi-resolution feature sequence back into its
        original unexpanded form. It achieves this by aggregating features using 
        the cached `contraction_map` and subsequently processing them through a 
        Shared Gated Linear Unit (GLU) over the aggregated depth dimension.
        
        Args:
            batch (dict): A dictionary containing:
                - `features` (torch.Tensor): Expanded features of shape `(N_expanded, C)`.
                - `contraction_map` (torch.Tensor): Map of shape `(N, D+1)` directing 
                  original points to their expanded feature indices.
                - `expansion_active` (bool): Flag indicating if expansion occurred.

        Returns:
            dict: The modified batch dictionary with:
                - Restored `features` tensor of shape `(N, C)`.
                - `expansion_active` flag set to False.
        """
        if not batch.get('expansion_active', False):
            return batch

        contraction_map = batch['contraction_map']
        expanded_features = batch['features']
        
        N, D_plus_1 = contraction_map.shape

        # Shared GLU projection
        proj = self.glu_proj(expanded_features) # (N_expanded, 2C)
        with torch.no_grad():
            valid_mask = (contraction_map != -1).unsqueeze(-1) # (N, D+1, 1)
            safe_contraction_map = contraction_map.clamp(min=0)
            
        contracted_stack = proj[safe_contraction_map] # (N, D+1, 2C)
        gates, feats = contracted_stack.chunk(2, dim=-1) # (N, D+1, C), (N, D+1, C)
        
        gates = gates.masked_fill(~valid_mask, float('-inf')) # (N, D+1, C), masked invalid gates
        gates = torch.softmax(gates, dim=1) # (N, D+1, C)
        reduced_feat = (gates * feats).sum(dim=1) # (N, C)

        batch['features'] = reduced_feat
        batch['expansion_active'] = False
        
        return batch

if __name__ == "__main__":
    from UniMD3D.models.models.ptv3.blocks.expansion import Expansion
    
    print("Testing Contraction Module...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test that Contraction cleanly undoes Expansion shapes
    batch = {}
    N = 100
    C = 16
    batch['features'] = torch.randn(N, C, device=device)
    batch['point_counts'] = torch.tensor([40, 60], dtype=torch.long, device=device)
    batch['point_offsets'] = torch.tensor([0, 40, 100], dtype=torch.long, device=device)
    batch['serialized_order'] = [torch.arange(N, device=device)]
    
    exp_mod = Expansion(max_depth=2, patch_size=8, drop_remainder=False).to(device)
    out_batch = exp_mod(batch)
    
    N_expanded = out_batch['features'].shape[0]
    
    cont_mod = Contraction(feature_dim=C).to(device)
    restored_batch = cont_mod(out_batch)
    
    assert restored_batch['features'].shape == (N, C)
    assert restored_batch.get('expansion_active') is False
    print("Contraction correctly restored the original point sequence dimensions.")
    
    # Test Gradient Leakage from invalid map entries
    batch_grad = {}
    batch_grad['expansion_active'] = True
    
    # We create an artificial inputs tensor where we can guarantee 
    # the last element (index -1) acts EXCLUSIVELY as our invalid pull destination
    feats = torch.randn(N_expanded + 1, C, device=device, requires_grad=True)
    batch_grad['features'] = feats
    
    # Create random contraction map pointing to valid ranges
    D_plus_1 = 3
    cmap = torch.randint(0, N_expanded, (N, D_plus_1), device=device)
    # Inject guaranteed invalid lookups to trigger our -1 masking logic
    cmap[10:20, 2] = -1
    cmap[50:60, 1] = -1
    batch_grad['contraction_map'] = cmap
    
    out_grad = cont_mod(batch_grad)
    loss = out_grad['features'].sum()
    loss.backward()
    
    grad_leak = feats.grad[-1].abs().sum().item()
    assert grad_leak == 0.0, f"Gradient leakage detected! Grad sum for invalid (-1) index: {grad_leak}"
    print("Contraction gradient leakage test passed (0.0 exact gradient sum across invalid dependencies).")
    print("All Contraction Tests Passed!")
