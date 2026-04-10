import torch
import torch.nn as nn
import copy
from typing import Dict
from UniMD3D.datasets.core.metadata import ScanType

class ConcatenatedInputEncoder(nn.Module):
    """
    A simple baseline substitute for VariedInputEncoder.
    
    Instead of projecting fields and using self/cross attention, this module:
    1. Concatenates all active fields defined in field_dims.
    2. Fills missing fields with 0s
    """
    def __init__(
        self, 
        field_dims: Dict[str, int],
        add_depth: bool = False
    ):
        super().__init__()

        self.add_depth = add_depth
        
        # Copy to avoid mutating input
        field_dims = copy.deepcopy(field_dims)

        # Add depth to field_dims if using depth and not already present
        if add_depth and 'depth' not in field_dims:
            field_dims['depth'] = 1
        
        # Add xyz to field_dims if not already present
        field_dims['xyz'] = 3

        # Store sorted fields for deterministic concatenation order
        self.fields = sorted(list(field_dims.keys()))
        self.field_dims = field_dims
        self.output_dim = sum(field_dims[f] for f in self.fields)

    def forward(self, batch: Dict) -> Dict:
        """
        Args:
            batch: Dictionary containing input tensors.
        Returns:
            batch: Dictionary with added 'features' key.
        """
        xyz = batch['xyz']
        N = xyz.shape[0]
        device = xyz.device

        # Depth Calculation
        if self.add_depth and 'depth' not in batch and batch["dataset_metadata"].scan_type == ScanType.SINGLE:
            with torch.no_grad():
                batch['depth'] = torch.linalg.norm(batch['xyz'], dim=1, keepdim=True)

        # Collect & Concatenate Fields
        concat_list = []
        
        for fname in self.fields:
            if fname in batch:
                # Field present: cast to float and append
                concat_list.append(batch[fname].float())
            else:
                # Field missing: sub in 0s
                # Shape: [N, D_field]
                f_dim = self.field_dims[fname]
                zero_tensor = torch.zeros((N, f_dim), device=device, dtype=torch.float32)
                concat_list.append(zero_tensor)

        # Stack shape: [N, Total_Input_Dim]
        features = torch.cat(concat_list, dim=1)
        batch['features'] = features
        return batch