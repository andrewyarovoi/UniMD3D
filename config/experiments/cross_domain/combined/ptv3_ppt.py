from UniMD3D.config.datasets.cross_domain.combined.default import *
from UniMD3D.datasets.mixed.datasets_weighting import WeightingStrategy
from UniMD3D.datasets.mixed.mixed_dataset import MixedDataset

experiment_name = "cross-domain_combined_ptv3_ppt"

# Dataloader settings (per Rank)
num_workers = 4
enable_model_amp = True

# Datasets
train_datasets_and_batch_sizes = [
    (scannet_20_train_dataset, 6),
    (s3dis_train_dataset, 3),
    (structured3d_train_dataset, 5),
    (nuscenes_train_dataset, 3),
    (semantic_kitti_train_dataset, 3),
    (waymo_train_dataset, 2),
]

val_datasets_and_batch_sizes = [
    (scannet_20_val_dataset, 1),
    (s3dis_val_dataset, 1),
    (structured3d_val_dataset, 1),
    (nuscenes_val_dataset, 3),
    (semantic_kitti_val_dataset, 3),
    (waymo_val_dataset, 2),
]

# Sampler settings
weighting_strategy = WeightingStrategy.PROPORTIONAL
seed = 0
shuffle = True
drop_last = True

# Define some shared parameters across model and framework
model_out_dim = 64 # Output dimension of the model and input dimension to task head
embed_dim = 512 # Final label and feature embedding dimension
head_learn_temp = False # Whether to learn temperature in task heads

# Compute merged input fields and labels
from UniMD3D.datasets.mixed.mixed_dataset import MixedDataset
datasets, _ = zip(*train_datasets_and_batch_sizes)
field_dims = MixedDataset.merge_fields(datasets)
combined_class_names, dataset_mappings = MixedDataset.merge_labels(datasets)

# Define the Baseline VIE
from UniMD3D.models.framework.vie.baseline import ConcatenatedInputEncoder
vie = ConcatenatedInputEncoder(
    field_dims=field_dims, 
    add_depth = False
)

# Define the model
from UniMD3D.models.models.ptv3.ptv3 import PointTransformerV3
_inner_model = PointTransformerV3(
    in_channels=vie.output_dim,
    order=["z", "z-trans", "hilbert", "hilbert-trans"],
    stride=(2, 2, 2, 2),
    enc_depths=(2, 2, 2, 6, 2),
    enc_channels=(32, 64, 128, 256, 512),
    enc_num_head=(2, 4, 8, 16, 32),
    enc_patch_size=(1024, 1024, 1024, 1024, 1024),
    dec_depths=(2, 2, 2, 2),
    dec_channels=(model_out_dim, 64, 128, 256),
    dec_num_head=(4, 4, 8, 16),
    dec_patch_size=(1024, 1024, 1024, 1024),
    mlp_ratio=4,
    qkv_bias=True,
    attn_drop=0.0,
    proj_drop=0.0,
    drop_path=0.3,
    pre_norm=True,
    shuffle_orders=True,
    use_fast=True,
    enc_only_mode=False,
    pdnorm=True, # Enables PPT
    pdnorm_dataset_names=[ds[0].metadata.name for ds in train_datasets_and_batch_sizes],
    enable_amp=enable_model_amp
)

# Define the framework
from UniMD3D.models.framework.framework import Framework
from UniMD3D.models.framework.heads.multi_head import MultiHead
from UniMD3D.models.framework.heads.segmentation import SegmentationHead
model = Framework(
    vie=vie,
    model=_inner_model,
    head=MultiHead(
        segmentation_head=SegmentationHead(
            input_dim=model_out_dim,
            embedding_dim=embed_dim,
            learn_temp=head_learn_temp
        ),
        enable_class=False,
        enable_seg=True,
        enable_det=False,
    )
)

# Define scheduler settings
import torch
import torch.optim as optim
epoch = 60
eval_interval = 5
optimizer_config = dict(
    type=optim.AdamW,
    lr=0.0001,
    weight_decay=0.05
)
scheduler_config = dict(
    type=torch.optim.lr_scheduler.OneCycleLR,
    max_lr=0.001,
    pct_start=0.05,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=200.0
)