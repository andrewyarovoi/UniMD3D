from functools import partial
import torch.nn as nn
from UniMD3D.config.datasets.individual.scannet_20.default import scannet_20_train_dataset, scannet_20_val_dataset

experiment_name = "single_scannet20_seg-det_framework_ptv3_batch_norm"

# Dataloader settings (per Rank)
num_workers = 4
enable_model_amp = True

# Datasets
train_datasets_and_batch_sizes = [
    (scannet_20_train_dataset, 4)
]

val_datasets_and_batch_sizes = [
    (scannet_20_val_dataset, 1)
]

# Define some shared parameters across model and framework
vie_out_dim = 32 # Output dimension of VIE module and input dimension to model
model_out_dim = 64 # Output dimension of the model and input dimension to task head
embed_dim = 512 # Final label and feature embedding dimension
head_learn_temp = False # Whether to learn temperature in task heads

# Define the model
from UniMD3D.models.models.ptv3.ptv3 import PointTransformerV3
_inner_model = PointTransformerV3(
    in_channels=vie_out_dim,
    order=["z", "z-trans", "hilbert", "hilbert-trans"],
    stride=(2, 2, 2, 2),
    enc_depths=(2, 2, 2, 6, 2),
    enc_channels=(vie_out_dim, 64, 128, 256, 512),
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
    pdnorm=False, # Disables PPT
    enable_amp=enable_model_amp,
    default_norm=partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
)

# Compute merged input fields
if (len(train_datasets_and_batch_sizes) > 1):
    from UniMD3D.datasets.mixed.mixed_dataset import MixedDataset
    field_dims = MixedDataset.merge_fields([ds[0] for ds in train_datasets_and_batch_sizes])
else:
    field_dims = train_datasets_and_batch_sizes[0][0].field_dims

# Define the framework
from UniMD3D.models.framework.framework import Framework
from UniMD3D.models.framework.vie.version2 import VariedInputEncoder
from UniMD3D.models.framework.heads.multi_head import MultiHead
from UniMD3D.models.framework.heads.segmentation import SegmentationHead
from UniMD3D.models.framework.heads.detection import DetectionHead
model = Framework(
    vie=VariedInputEncoder(
        field_dims=field_dims, 
        proj_dim=32,
        output_dim=vie_out_dim,
        add_depth = False,
        xyz_fuse_strategy = 'concat',
        norm_before_proj = True,
        norm_layer=nn.BatchNorm1d,
        use_shift = False
    ),
    model=_inner_model,
    head=MultiHead(
        segmentation_head=SegmentationHead(
            input_dim=model_out_dim,
            embedding_dim=embed_dim,
            learn_temp=head_learn_temp
        ),
        detection_head=DetectionHead(
            input_dim=model_out_dim,
            embedding_dim=embed_dim,
            hidden_dim=64,
            class_pred_loss_weight=1.0,
            offset_reg_loss_weight=1.0,
            box_loss_weight=1.0,
            iou_score_loss_weight=1.0,
            iou_thresh=1.0
        ),
        enable_class=False,
        enable_seg=True,
        enable_det=True,
    )
)

# Define scheduler settings
import torch
import torch.optim as optim
epoch = 800
eval_interval = 10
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