import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
import warnings, copy
from typing import Dict, Optional, Tuple, List
from UniMD3D.datasets.core.metadata import ScanType, TaskType

class FieldProjector(nn.Module):
    """
    Projects varied input fields into a shared embedding space, each via its own linear layer. Additionally adds 
    embeddings for metadata fields and optionally, depth.
    """
    def __init__(self, field_dims: Dict[str, int], model_dim: int, add_depth: bool = False, add_xyz: bool = False):
        """
        Projects varied input fields into a shared embedding space, each via its own linear layer. Additionally adds 
        embeddings for metadata fields and optionally, depth.
        
        Args:
            field_dims: Dictionary mapping field names to their input dimensions.
            model_dim: Dimension of the output embedding space.
            add_depth: Whether to add a depth field if not present.
            add_xyz: Whether to include or remove the xyz field in field projector.
        """
        super().__init__()
        self.add_depth = add_depth

        # Copy to avoid mutating input
        field_dims = copy.deepcopy(field_dims)

        # Add depth to field_dims if using depth and not already present
        if add_depth and 'depth' not in field_dims:
            field_dims['depth'] = 1
        
        # Add xyz if add_xyz set to true, otherwise remove it
        if add_xyz:
            field_dims['xyz'] = 3
        else:
            field_dims.pop('xyz', None)

        # Sort for deterministic stacking order (exclude 'xyz' which is geometric context, not feature)
        self.fields = sorted(list(field_dims.keys()))
        self.projectors = nn.ModuleDict({f: nn.Linear(field_dims[f], model_dim) for f in self.fields})
        
        # Metadata embeddings
        self.scan_emb = nn.Embedding(len(ScanType), model_dim)
        self.task_emb = nn.Embedding(len(TaskType), model_dim)

        # Global learned token (Q/K/V anchor)
        self.global_token = nn.Parameter(torch.zeros(1, 1, model_dim))
        nn.init.trunc_normal_(self.global_token, std=0.02)
    
    # We explicitly prevent autocasting to ensure we do not lose precision on raw inputs
    @torch.autocast(enabled=False, device_type="cuda")
    def _project_fields(self, field_names: List[str], field_tensors: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Projects specific fields into the shared embedding space.
        Args:
            field_names: List of field names to project.
            field_tensors: List of tensors corresponding to the field names.
        """
        projections = []
        for name, tensor in zip(field_names, field_tensors):
            # Proj: [N, D_in] -> [N, 1, D_model]
            out = self.projectors[name](tensor.float()).unsqueeze(1)
            projections.append(out)
        return projections

    # We explicitly prevent autocasting to ensure we do not lose precision on raw inputs
    @torch.autocast(enabled=False, device_type="cuda")
    def forward(self, batch: dict) -> Tuple[torch.Tensor, int]:
        """
        Projects specific fields and metadata into a unified stack.

        Args:
            batch: Dictionary with field_dims in keys, as well as 'metadata'.
        Returns: [N, Seq_Len, d_model]
        """
        xyz = batch['xyz']
        N = xyz.shape[0]

        if self.add_depth and 'depth' not in batch and batch["dataset_metadata"].scan_type == ScanType.SINGLE:
            # Only strictly valid logic for Single viewpoint scans usually
            with torch.no_grad():
                batch['depth'] = torch.linalg.norm(batch['xyz'], dim=1, keepdim=True)

        # Get Metadata embeddings
        s_emb = self.scan_emb(batch['dataset_metadata'].scan_type_idx.view(1, -1)).expand(N, -1, -1)
        t_emb = self.task_emb(batch['dataset_metadata'].task_type_idx.view(1, -1)).expand(N, -1, -1)
        g_emb = self.global_token.expand(N, -1, -1)
        n_meta = 2 + t_emb.shape[1]  # ScanType + TaskType(s) + GlobalToken

        # Collect valid fields
        active_field_tensors = []
        active_field_names = []
        for fname in self.fields:
            if fname in batch:
                active_field_names.append(fname)
                active_field_tensors.append(batch[fname])

        field_feats = self._project_fields(active_field_names, active_field_tensors)
        x = torch.cat([s_emb, t_emb, g_emb] + field_feats, dim=1)

        return x, n_meta

class CrossFeatureAttention(nn.Module):
    """
    Optimized Self-Attention Block using PyTorch's scaled dot-product attention with backend selection and optional
    chunking.
    """
    def __init__(self, 
                 model_dim: int, 
                 num_heads: int, 
                 dropout: float = 0.0, 
                 use_fast: bool = False, 
                 chunk_size: Optional[int] = None):
        """
        Creates a Self-Attention Block.
        
        Args: 
            model_dim: Dimension of the input features and output features.
            num_heads: Number of attention heads.
            dropout: Dropout rate.
            use_fast: Whether to use SDPA fast-attention if available.
            chunk_size: Optional chunk size for processing large batches.
        """
        super().__init__()

        assert model_dim % num_heads == 0, "model_dim must be divisible by num_heads"

        self.model_dim = model_dim
        self.norm = nn.LayerNorm(model_dim)
        self.qkv_enc = nn.Linear(model_dim, 3 * model_dim, bias=False)
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        self.chunk_size = chunk_size
        self.dropout = dropout
        self.backend = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION] if use_fast else [SDPBackend.MATH]
        self.out_enc = nn.Sequential(
            nn.Linear(model_dim, model_dim * 4),
            nn.GELU(),
            nn.Linear(model_dim * 4, model_dim)
        )

        if use_fast and (self.chunk_size is None or self.chunk_size >= 65536):
            warnings.warn("Flash Attention often requires chunk_size < 65536 to avoid errors.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Standard Multi-Head Self Attention Block.
        Args:
            x: Input features of shape [N, S, D]
        Returns: Output features of shape [N, S, D]
        """
        N, S, _ = x.shape
        
        resid = x
        x = self.norm(x)
        
        # Fused projection: [N, S, 3*D]
        qkv = self.qkv_enc(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape for SDPA: [N, Heads, S, Head_Dim]
        q = q.view(N, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(N, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(N, S, self.num_heads, self.head_dim).transpose(1, 2)

        # Perform self-attention with backend selection and optional chunking
        dropout = self.dropout if self.training else 0.0
        if self.chunk_size == None or N <= self.chunk_size:
            with sdpa_kernel(self.backend):
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout)
        else:
            outs = []
            for i in range(0, N, self.chunk_size):
                d_slice = slice(i, i + self.chunk_size)
                with sdpa_kernel(self.backend):
                    outs.append(F.scaled_dot_product_attention(q[d_slice], k[d_slice], v[d_slice], dropout_p=dropout))
            out = torch.cat(outs, dim=0)

        # Reshape back: [N, S, D]
        out = out.transpose(1, 2).contiguous().view(N, S, self.model_dim)
        out = self.out_enc(out)
        
        return out + resid
    
class FeatureAggregator(nn.Module):
    """
    Optimized Cross-Attention Aggregator using a learned CLS token to aggregate features via attention.
    """
    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 num_heads: int,
                 dropout: float = 0.0,
                 use_fast: bool = False, 
                 chunk_size: Optional[int] = None):
        """
        Aggregates features via cross-attention using a learned CLS token. Attention can be performed with optional 
        chunking and backend selection.
        
        Args:
            input_dim: Dimension of the input features.
            output_dim: Dimension of the output features.
            num_heads: Number of attention heads.
            dropout: Dropout rate.
            use_fast: Whether to use SDPA fast-attention if available.
            chunk_size: Optional chunk size for processing large batches.
        """
        super().__init__()

        assert output_dim % num_heads == 0, "output_dim must be divisible by num_heads"

        self.cls_token = nn.Parameter(torch.zeros(1, 1, output_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.output_dim = output_dim
        self.feature_norm = nn.LayerNorm(input_dim)
        self.cls_norm = nn.LayerNorm(output_dim)
        self.kv_enc = nn.Linear(input_dim, 2 * output_dim, bias=False)
        self.head_dim = output_dim // num_heads
        self.num_heads = num_heads
        self.dropout = dropout
        self.chunk_size = chunk_size
        self.backend = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION] if use_fast else [SDPBackend.MATH]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Cross Attention Aggregation.
        Query = CLS Token, Key/Value = x (Encoder Output)
        
        Args:
            x: Input features of shape [N, S, D_in]
        
        Returns:
            Output features of shape [N, D_out]
        """
        N, S, _ = x.shape

        # Normalize inputs
        x = self.feature_norm(x)
        
        # Project features to K, V: [N, S, 2 * D_out]
        kv = self.kv_enc(x)
        k, v = kv.chunk(2, dim=-1)

        # Reshape K, V: [N, Heads, S, Head_Dim]
        k = k.view(N, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(N, S, self.num_heads, self.head_dim).transpose(1, 2)

        # Prepare Query (CLS): [1, 1, D_out] -> [N, Heads, 1, Head_Dim]
        q = self.cls_norm(self.cls_token).view(1, 1, self.num_heads, self.head_dim).transpose(1, 2).expand(N, -1, -1, -1)

        # Perform cross-attention with backend selection and optional chunking
        dropout = self.dropout if self.training else 0.0
        if self.chunk_size == None or N <= self.chunk_size:
            with sdpa_kernel(self.backend):
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout)
        else:
            outs = []
            for i in range(0, N, self.chunk_size):
                d_slice = slice(i, i + self.chunk_size)
                with sdpa_kernel(self.backend):
                    outs.append(F.scaled_dot_product_attention(q[d_slice], k[d_slice], v[d_slice], dropout_p=dropout))
            out = torch.cat(outs, dim=0)

        # Reshape into: [N, D_out]
        out = out.transpose(1, 2).contiguous().view(N, self.output_dim)
        return out

class SDPAKernelWrapper(nn.Module):
    """
    Wraps any nn.Module to enforce specific SDPA backends during its forward pass.
    """
    def __init__(self, module: nn.Module, backends: List[SDPBackend]):
        super().__init__()
        self.module = module
        self.backends = backends

    def forward(self, *args, **kwargs):
        with sdpa_kernel(self.backends):
            return self.module(*args, **kwargs)

class VariedInputEncoder(nn.Module):
    """
    Varied Input Encoder (VIE)
    
    Projects varied NxC input fields into a shared embedding space, applies self-attention across fields (per point), 
    and aggregates into a dense representation via cross attention with learned token.
    """
    def __init__(
        self, 
        field_dims: Dict[str, int], 
        model_dim: int = 32,
        output_dim: int = 64,
        num_heads: int = 4, 
        dropout: float = 0.0,
        add_depth: bool = False,
        fuse_xyz_pre: bool = False,
        fuse_xyz_post: bool = True,
        use_fast: bool = False,
        use_transformer: bool = False,
        chunk_size: Optional[int] = None
    ):
        super().__init__()

        # Ensure embedding dims are divisible by heads
        assert model_dim % num_heads == 0, "model_dim must be divisible by num_heads"
        assert output_dim % num_heads == 0, "output_dim must be divisible by num_heads"

        # Define field projector
        self.field_projector = FieldProjector(field_dims, model_dim, add_depth, fuse_xyz_pre)
        
        # Define field encoder
        if (use_transformer):
            backend = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION] if use_fast else [SDPBackend.MATH]
            self.field_enc = SDPAKernelWrapper(
                nn.TransformerEncoderLayer(
                    d_model=model_dim,
                    nhead=num_heads,
                    dim_feedforward=model_dim * 4,
                    dropout=dropout,
                    activation='gelu',
                    batch_first=True,
                    norm_first=True
                ),
                backend
            )
        else:
            self.field_enc = CrossFeatureAttention(
                model_dim,
                num_heads,
                dropout,
                use_fast,
                chunk_size
            )

        # Define feature aggregator
        self.field_aggr = FeatureAggregator(
            model_dim,
            output_dim,
            num_heads,
            dropout,
            use_fast, chunk_size
        )

        # Fuse xyz if fuse_xyz_post enabled
        self.fuse_xyz_post = fuse_xyz_post
        if (fuse_xyz_post):
            self.out_lin = nn.Linear(output_dim + 3, output_dim)
        else:
            self.out_lin = nn.Linear(output_dim, output_dim)
    
    def forward(self, batch: Dict) -> Dict:
        """
        Args:
            batch: Dictionary with field_dims in keys.
        
        Returns:
            batch with added 'features' key with dense feature representation.
        """
        features, _ = self.field_projector(batch)
        features = self.field_enc(features)
        features = self.field_aggr(features)
        
        if (self.fuse_xyz_post):
            features = torch.cat([features.float(), batch['xyz']], dim=-1)
            features = self.out_lin(features)
        else:
            features = self.out_lin(features)

        batch['features'] = features
        return batch
    
if __name__ == "__main__":
    from UniMD3D.config.datasets.in_domain.debug.debug import *

    # Note that if you are using flash attention, you may need to set chunk size to something around 32768
    vie = VariedInputEncoder(
        field_dims=mixed_dataset.field_dims, 
        model_dim=32, 
        output_dim=64, 
        num_heads=4, 
        dropout=0.1,
        add_depth = False,
        use_fast = True,
        use_transformer = False,
        chunk_size=32768
    ).cuda()        
    
    print(f"Dataloader has {len(dataloader)} batches.")

    for batch in dataloader:
        # Move batch to device
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.cuda()
            if type(v).__name__ == "DatasetMetadata":
                batch[k] = v.to_device("cuda")

        out = vie(batch)

        print(out)
        break