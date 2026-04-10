import torch
import torch.nn as nn
import copy, math
from typing import Dict, Literal
from UniMD3D.datasets.core.metadata import ScanType, TaskType

class FourierEncoder(nn.Module):
    def __init__(self, input_dim=3, min_freq=-5, max_freq=5):
        """
        Encodes 3D coordinates into high-dimensional Fourier features.
        
        This module maps input coordinates (x, y, z) to a higher dimensional space using sinusoidal functions
        at different frequencies. This allows Multi-Layer Perceptrons (MLPs) to learn high-frequency functions
        in low-dimensional domains (like 3D space), as described in "Fourier Features Let Networks Learn 
        High Frequency Functions in Low Dimensional Domains" (Tancik et al., 2020).
        
        The encoding is defined as:
            gamma(v) = [v, sin(2^k * pi * v), cos(2^k * pi * v), ...] for k in [min_freq, max_freq)

        Args:
            input_dim (int): Number of input dimensions (default: 3 for XYZ coordinates).
            min_freq (int): The base-2 log of the minimum frequency.
            max_freq (int): The base-2 log of the maximum frequency.
        """
        super().__init__()
        self.input_dim = input_dim
        self.n_freqs = max_freq - min_freq
        self.out_dim = input_dim * self.n_freqs * 2 + input_dim

        # Define the frequency bands
        freq_bands = 2.0 ** torch.linspace(min_freq, max_freq-1, self.n_freqs)
        self.register_buffer('freq_bands', freq_bands)

    def forward(self, xyz):
        """
        Applies Fourier encoding to the input coordinates.

        Args:
            xyz (torch.Tensor): [N, input_dim] Input coordinates (typically N, 3).
            
        Returns:
            torch.Tensor: [N, out_dim] Fourier encoded features. 
                The output dimension is input_dim * (1 + 2 * (max_freq - min_freq)).
        """
        out = [xyz]
        for freq in self.freq_bands:
            for func in [torch.sin, torch.cos]:
                out.append(func(xyz * freq * math.pi))
        
        return torch.cat(out, dim=-1)

class VariedInputEncoder(nn.Module):
    """
    Varied Input Encoder (VIE) for processing point clouds with heterogeneous attributes.
    
    This encoder handles points that may have different sets of available attributes (fields).
    It projects each available field into a common latent space, augments them with metadata 
    embeddings (scan type, task type), and aggregates them into a single dense representation 
    per point using a learnable weighting mechanism (similar to attention).
    
    Key Features:
    - Handles missing fields gracefully (only available fields contribute).
    - Uses learnable Key-Query pairs to weight the importance of each field dynamically.
    - Can fuse spatial information (XYZ) using various strategies (Linear, Fourier, etc.).
    - Supports task and scan-specific embeddings to condition the features.
    """
    def __init__(
        self, 
        field_dims: Dict[str, int], 
        proj_dim: int = 32,
        kq_dim: int = 16,
        output_dim: int = 64,
        add_depth: bool = False,
        xyz_fuse_strategy: Literal['none', 'concat', 'linear', 'fourier'] = 'none',
        norm_layer=nn.BatchNorm1d,
        norm_before_proj: bool = False,
        norm_after_proj: bool = False,
        use_shift: bool = False,
    ):
        """
        Initializes the VariedInputEncoder.

        Args:
            field_dims (Dict[str, int]): A dictionary mapping field names (e.g., 'rgb', 'normal') 
                to their input dimensionality.
            proj_dim (int): The dimension of the shared embedding space where all fields are projected.
                Defaults to 32.
            kq_dim (int): The dimension of the Key and Query vectors used to compute field importance weights.
                Defaults to 16.
            output_dim (int): The dimension of the final aggregated feature output.
                Defaults to 64.
            add_depth (bool): If True, automatically computes the 'depth' (L2 norm of XYZ) as an 
                additional field if it's not present in the input. Useful for single-view scans.
            xyz_fuse_strategy (Literal['none', 'concat', 'linear', 'fourier']): Strategy to fuse 
                the original 3D coordinates into the aggregated features:
                - 'none': Do not fuse XYZ (only use field features).
                - 'concat': Concatenate XYZ to features and project.
                - 'linear': Project XYZ linearly and concatenate.
                - 'fourier': Use Fourier encoding for XYZ and concatenate.
            norm_layer (nn.Module): A normalization layer to apply to the input fields.
            norm_before_proj (bool): If True, applies the chosen norm to input fields before projection.
                WARNING: LayerNorm before projection on raw low-dim inputs (like xyz) can destroy geometric meaning.
            norm_after_proj (bool): If True, applies the chosen norm to projected embeddings.
            use_shift (bool): If True, adds a learnable, field-specific bias (shift) to the 
                projected embeddings before aggregation.
        """
        super().__init__()
        self.add_depth = add_depth

        # Copy to avoid mutating input
        field_dims = copy.deepcopy(field_dims)
        if add_depth:
            field_dims['depth'] = 1
        else:
            field_dims.pop('depth', None)
        
        # Sort for deterministic stacking order
        self.fields = sorted(list(field_dims.keys()))
        self.projectors = nn.ModuleDict()

        for f in self.fields:
            layers = []
            if norm_before_proj:
                layers.append(norm_layer(field_dims[f]))
            layers.append(nn.Linear(field_dims[f], proj_dim))
            if norm_after_proj:
                layers.append(norm_layer(proj_dim))
            self.projectors[f] = nn.Sequential(*layers)
        
        # Metadata embeddings
        self.scan_emb = nn.Embedding(len(ScanType), proj_dim)
        self.task_emb = nn.Embedding(len(TaskType), proj_dim)

        # Key - Query embeddings
        self.scan_kq = nn.Embedding(len(ScanType), 2*kq_dim)
        self.task_kq = nn.Embedding(len(TaskType), 2*kq_dim)
        self.feature_kq = nn.ParameterDict({
            fieldname: nn.Parameter(torch.empty(1, 2 * kq_dim)) 
            for fieldname in self.fields
        })
        for param in self.feature_kq.values():
            nn.init.trunc_normal_(param, std=0.02)

        # Optional feature shift
        self.use_shift = use_shift
        if use_shift:
            self.feature_shift = nn.ParameterDict({
                fieldname: nn.Parameter(torch.zeros(1, proj_dim)) 
                for fieldname in self.fields
            })

        # XYZ embedding
        if xyz_fuse_strategy == 'none':
            self.fuse_xyz = False
            self.final = nn.Linear(proj_dim, output_dim)
        else:
            self.fuse_xyz = True
        
        if xyz_fuse_strategy == 'concat':
            self.xyz_projector = nn.Identity()
            self.final = nn.Linear(proj_dim + 3, output_dim)
        elif xyz_fuse_strategy == 'linear':
            self.xyz_projector = nn.Linear(3, proj_dim)
            self.final = nn.Linear(2 * proj_dim, output_dim)
        elif xyz_fuse_strategy == 'fourier':
            self.xyz_projector = FourierEncoder()
            self.final = nn.Linear(proj_dim + self.xyz_projector.out_dim, output_dim)
            
    def forward(self, batch: Dict) -> Dict:
        """
        Forward pass to encode a batch of points with varied fields.

        Args:
            batch (Dict[str, torch.Tensor]): A dictionary containing the point cloud data.
                Required keys:
                - 'xyz' (torch.Tensor): [N, 3] Point coordinates.
                - 'dataset_metadata' containing scan_type_idx (torch.Tensor): [1] or [N] Index for the scan type embedding.
                - 'task_type_idx' (torch.Tensor): [1] or [N] Index for the task type embedding.
                - Any keys present in `self.fields` (e.g., 'rgb', 'normal'). Missing keys are ignored.
        
        Returns:
            Dict[str, torch.Tensor]: The input batch dictionary with an additional key:
            - 'features' (torch.Tensor): [N, output_dim] The dense feature representation for each point.
        """
        xyz = batch['xyz']
        N = xyz.shape[0]

        if self.add_depth and 'depth' not in batch and batch["dataset_metadata"].scan_type == ScanType.SINGLE:
            # Only strictly valid logic for Single viewpoint scans usually
            with torch.no_grad():
                batch['depth'] = torch.linalg.norm(batch['xyz'], dim=1, keepdim=True)

        # Collect fields
        projections = []
        kqs = []
        if self.use_shift: 
            shifts = []
        for name in self.fields:
            if name in batch:
                projections.append(self.projectors[name](batch[name].float()).unsqueeze(1))
                kqs.append(self.feature_kq[name])
                if self.use_shift: 
                    shifts.append(self.feature_shift[name])

        # Collect metadata
        scan_type_idx = batch['dataset_metadata'].scan_type_idx.view(1, -1)
        projections.append(self.scan_emb(scan_type_idx).expand(N, -1, -1))
        kqs.append(self.scan_kq(scan_type_idx.flatten()))

        task_type_idx = batch['dataset_metadata'].task_type_idx.view(1, -1)
        projections.append(self.task_emb(task_type_idx).expand(N, -1, -1))
        kqs.append(self.task_kq(task_type_idx.flatten()))

        # Compute weights
        kqs = torch.cat(kqs, dim=0)
        k, q = kqs.chunk(2, dim=-1)
        scale = (k @ q.T).sigmoid().sum(dim=-1)
        
        # Compute fused features
        x = torch.cat(projections, dim=1)
        x *= scale.view(1, -1, 1)
        if self.use_shift:
            shifts = torch.cat(shifts, dim=0)
            x[:, :shifts.shape[0], :] += shifts.unsqueeze(0)
        x = x.sum(dim=1)

        # Fuse XYZ
        if self.fuse_xyz:
            xyz = self.xyz_projector(xyz)
            x = torch.cat([x, xyz], dim=-1)
        x = self.final(x)

        batch['features'] = x
        return batch
    
if __name__ == "__main__":
    from UniMD3D.config.datasets.in_domain.debug.debug import *

    # Note that if you are using flash attention, you may need to set chunk size to something around 32768
    vie = VariedInputEncoder(
        field_dims=mixed_dataset.field_dims,
        norm_before_proj=True,
        use_shift=True,
        xyz_fuse_strategy='fourier'
    )     
    
    print(f"Dataloader has {len(dataloader)} batches.")

    for batch in dataloader:
        breakpoint()
        out = vie(batch)
        print(out)
        break