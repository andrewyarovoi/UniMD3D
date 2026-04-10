"""
Adapted from Point Transformer v3 Model (Pointcept detached version)

Original Authors: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Refactored and Optimized By: Andrew Yarovoi (ayarovoi3@gatech.edu)
Please cite Point Transformer v3 and UniMD3D if this code is helpful to you.
"""

from functools import partial
import torch
import torch.nn as nn

from UniMD3D.models.models.ptv3.blocks.batch_module import BatchModule
from UniMD3D.models.models.ptv3.blocks.auto_dispatch import AutoDispatchContainer
from UniMD3D.models.models.ptv3.blocks.pdnorm import PDNorm
from UniMD3D.models.models.ptv3.blocks.embedding import Embedding
from UniMD3D.models.models.ptv3.blocks.transformer_block import Block
from UniMD3D.models.models.ptv3.blocks.pooling import SerializedPooling, SerializedUnpooling
from UniMD3D.models.models.ptv3.utils.helpers import prepare_for_spconv, serialize

@torch.compiler.disable
class PointTransformerV3(BatchModule):
    def __init__(
        self,
        in_channels=6,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(32, 64, 128, 256, 512),
        enc_num_head=(2, 4, 8, 16, 32),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        dec_depths=(2, 2, 2, 2),
        dec_channels=(64, 64, 128, 256),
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
        pdnorm=False,
        pdnorm_embedding_dim=256,
        pdnorm_decouple=True,
        pdnorm_adaptive=True,
        pdnorm_dataset_names=("ScanNet", "S3DIS", "Structured3D"),
        enable_amp=False,
        default_norm=partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01),
        transformer_norm=nn.LayerNorm,
        expansion_depth=0
    ):
        super().__init__()
        self.enable_amp = enable_amp
        self.num_stages = len(enc_depths)
        self.order = [order] if isinstance(order, str) else order
        self.enc_only_mode = enc_only_mode
        self.shuffle_orders = shuffle_orders

        assert self.num_stages == len(stride) + 1
        assert self.num_stages == len(enc_depths)
        assert self.num_stages == len(enc_channels)
        assert self.num_stages == len(enc_num_head)
        assert self.num_stages == len(enc_patch_size)
        assert self.enc_only_mode or self.num_stages == len(dec_depths) + 1
        assert self.enc_only_mode or self.num_stages == len(dec_channels) + 1
        assert self.enc_only_mode or self.num_stages == len(dec_num_head) + 1
        assert self.enc_only_mode or self.num_stages == len(dec_patch_size) + 1

        # create dataset context vector if needed
        if pdnorm and pdnorm_adaptive:
            self.generate_dataset_context = True
            self.name_to_dataset_context_idx = {name: idx for idx, name in enumerate(pdnorm_dataset_names)}
            self.dataset_context_embeddings = nn.Embedding(
                num_embeddings=len(pdnorm_dataset_names),
                embedding_dim=pdnorm_embedding_dim
            )
            nn.init.normal_(self.dataset_context_embeddings.weight, mean=0.0, std=1e-3)
        else:
            self.generate_dataset_context = False

        # norm layers
        if pdnorm:
            norm_layer = partial(
                PDNorm,
                context_channels=pdnorm_embedding_dim,
                norm_layer=default_norm,
                dataset_names=pdnorm_dataset_names,
                decouple=pdnorm_decouple,
                adaptive=pdnorm_adaptive,
            )
            trans_norm_layer = partial(
                PDNorm,
                context_channels=pdnorm_embedding_dim,
                norm_layer=transformer_norm,
                dataset_names=pdnorm_dataset_names,
                decouple=pdnorm_decouple,
                adaptive=pdnorm_adaptive,
            )
        else:
            norm_layer = default_norm
            trans_norm_layer = transformer_norm

        # activation layers
        act_layer = nn.GELU

        self.embedding = Embedding(
            in_channels=in_channels,
            embed_channels=enc_channels[0],
            norm_layer=norm_layer,
            act_layer=act_layer,
        )

        # encoder
        enc_drop_path = [
            x.item() for x in torch.linspace(0, drop_path, sum(enc_depths))
        ]
        self.enc = AutoDispatchContainer()
        for s in range(self.num_stages):
            enc_drop_path_ = enc_drop_path[sum(enc_depths[:s]) : sum(enc_depths[: s + 1])]
            enc = AutoDispatchContainer()
            if s > 0:
                enc.add(
                    SerializedPooling(
                        in_channels=enc_channels[s - 1],
                        out_channels=enc_channels[s],
                        stride=stride[s - 1],
                        norm_layer=norm_layer,
                        act_layer=act_layer,
                    ),
                    name="down",
                )
            for i in range(enc_depths[s]):
                enc.add(
                    Block(
                        feature_dim=enc_channels[s],
                        num_heads=enc_num_head[s],
                        patch_size=enc_patch_size[s],
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        drop_path=enc_drop_path_[i],
                        norm_layer=trans_norm_layer,
                        act_layer=act_layer,
                        pre_norm=pre_norm,
                        order_index=i % len(self.order),
                        use_fast=use_fast,
                        cpe_indice_key=f"stage{s}",
                        enable_amp=self.enable_amp,
                        expansion_depth=expansion_depth
                    ),
                    name=f"block{i}",
                )
            if len(enc) != 0:
                self.enc.add(module=enc, name=f"enc{s}")

        # decoder
        if not self.enc_only_mode:
            dec_drop_path = [
                x.item() for x in torch.linspace(0, drop_path, sum(dec_depths))
            ]
            self.dec = AutoDispatchContainer()
            dec_channels = list(dec_channels) + [enc_channels[-1]]
            for s in reversed(range(self.num_stages - 1)):
                dec_drop_path_ = dec_drop_path[sum(dec_depths[:s]) : sum(dec_depths[: s + 1])]
                dec_drop_path_.reverse()
                dec = AutoDispatchContainer()
                dec.add(
                    SerializedUnpooling(
                        in_channels=dec_channels[s + 1],
                        skip_channels=enc_channels[s],
                        out_channels=dec_channels[s],
                        norm_layer=norm_layer,
                        act_layer=act_layer,
                    ),
                    name="up",
                )
                for i in range(dec_depths[s]):
                    dec.add(
                        Block(
                            feature_dim=dec_channels[s],
                            num_heads=dec_num_head[s],
                            patch_size=dec_patch_size[s],
                            mlp_ratio=mlp_ratio,
                            qkv_bias=qkv_bias,
                            attn_drop=attn_drop,
                            proj_drop=proj_drop,
                            drop_path=dec_drop_path_[i],
                            norm_layer=trans_norm_layer,
                            act_layer=act_layer,
                            pre_norm=pre_norm,
                            order_index=i % len(self.order),
                            use_fast=use_fast,
                            cpe_indice_key=f"stage{s}",
                            enable_amp=self.enable_amp,
                            expansion_depth=expansion_depth
                        ),
                        name=f"block{i}",
                    )
                self.dec.add(module=dec, name=f"dec{s}")

    def forward(self, batch):
        # Add dataset context if needed for PDNorm
        if self.generate_dataset_context:
            dataset_context_idx = self.name_to_dataset_context_idx[batch['dataset_metadata'].name]
            batch['dataset_context'] = self.dataset_context_embeddings(
                torch.tensor(dataset_context_idx, device=batch['features'].device)
            )

        # Serialize the point cloud
        batch = serialize(batch, order=self.order, shuffle_orders=self.shuffle_orders)

        # Prepare the batch for usage with spconv
        batch = prepare_for_spconv(batch)
        
        # Process data through model
        batch = self.embedding(batch)
        batch = self.enc(batch)
        if not self.enc_only_mode:
            batch = self.dec(batch)
        
        return batch
