import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import copy
from typing import List, Union, Callable, Type, Optional, Tuple
from UniMD3D.models.framework.heads.loss.sigmoid_focal import SigmoidFocalLoss
from UniMD3D.models.framework.heads.loss.iou_3d import RotatedIoU3DLoss, AxisAlignedIoU3DLoss
from UniMD3D.models.framework.heads.helpers.nms import nms3d_oriented
import cuml.cluster as cucluster
import cupy as cp

class FFN(nn.Module):
    """
    A Sequential Feed Forward Network with a flexible, but simple interface. The FFN will look like:
    
    Input -> [Optional Norm] -> [Linear -> Non-linearity -> Optional Norm] * (N-1) -> Linear -> [Optional Residual]

    Examples:
        >>> # Standard usage with types (will auto-instantiate with dimensions)
        >>> model = FFN([16, 32, 64], norm=nn.LayerNorm)
        
        >>> # Using factory functions (e.g. for custom hyperparameters)
        >>> from functools import partial
        >>> norm_factory = partial(nn.BatchNorm1d, momentum=0.01)
        >>> model = FFN([16, 32, 64], norm=norm_factory)
        
        >>> # Using lambdas
        >>> model = FFN([16, 32], non_linearity=lambda: nn.LeakyReLU(0.2))

    Args:
        feature_dims (List[int]): Dimensions [In, Hidden1, ..., Out].
        non_linearity (Type[nn.Module] | Callable[[], nn.Module]): Activation factory (default: nn.GELU).
        initial_norm (Type[nn.Module] | Callable[[int], nn.Module] | None): Norm before first layer.
        norm (Type[nn.Module] | Callable[[int], nn.Module] | None): Norm after each hidden layer.
        include_residual (bool): Adds input to output if dimensions match.
    """
    def __init__(self, 
                 feature_dims: List[int], 
                 non_linearity: Union[Type[nn.Module], Callable[[], nn.Module]] = nn.GELU, 
                 initial_norm: Optional[Union[Type[nn.Module], Callable[[int], nn.Module]]] = nn.LayerNorm,
                 norm: Optional[Union[Type[nn.Module], Callable[[int], nn.Module]]] = None,
                 include_residual: bool = False):
        super().__init__()
        assert len(feature_dims) >= 2, "feature_dims must have length >= 2"
        self.include_residual = include_residual
        
        def instantiate(m, dim=None):
            if m is None:
                return nn.Identity()
            if isinstance(m, nn.Module):
                return copy.deepcopy(m)
            
            if dim is not None:
                try:
                    return m(dim)
                except TypeError:
                    return m()
            return m()

        layers = []
        if initial_norm is not None:
            layers.append(instantiate(initial_norm, feature_dims[0]))
            
        for i in range(len(feature_dims) - 1):
            layers.append(nn.Linear(feature_dims[i], feature_dims[i+1]))
            if i < len(feature_dims) - 2:
                layers.append(instantiate(non_linearity))
                if norm is not None:
                    layers.append(instantiate(norm, feature_dims[i+1]))
        
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass for the FFN.
        
        Args:
            x (torch.Tensor): Input tensor.
            
        Returns:
            torch.Tensor: Output tensor.
        """
        out = self.net(x)
        if self.include_residual and x.shape[-1] == out.shape[-1]:
            return x + out
        return out

class Segmentor(nn.Module):
    """
    Predicts the class probability for each label embedding by predicting 
    a per-class offset and scale (temperature) used to adjust the raw similarities.

    Args:
        feature_dim (int): Dimension of the input point features.
        label_dim (int): Dimension of the label embeddings.
        hidden_dim (int): Hidden dimension for the MLP.
        temperature (float, optional): Initial temperature (scale). Defaults to 0.05.
        min_temp (float, optional): Minimum allowed temperature. Defaults to 0.01.
    """
    def __init__(self,
                 feature_dim: int,
                 label_dim: int, 
                 hidden_dim: int,
                 temperature: float = 0.05, 
                 min_temp: float = 0.01):
        super().__init__()
        self.feature_proj = nn.Linear(feature_dim, label_dim)
        self.mlp = FFN(feature_dims=[label_dim, hidden_dim, 2])
        
        # Initialize output projection parameters
        nn.init.normal_(self.mlp.net[-1].weight, mean=0.0, std=1e-4)
        if self.mlp.net[-1].bias is not None:
            nn.init.zeros_(self.mlp.net[-1].bias)
            pi = 0.01 # Set bias for offset such that initial background probability is small
            target_logit = -math.log((1 - pi) / pi) * temperature
            self.mlp.net[-1].bias.data[0] = target_logit

        self.scale_offset = np.log(1.0 / temperature)
        self.max_scale = 1.0 / min_temp

    def forward(self, features: torch.Tensor, label_embs: torch.Tensor) -> torch.Tensor:
        """
        Computes the final class similarities by applying learned per-class offsets and scales to 
        the raw similarity logits.

        Args:
            features (torch.Tensor): (N, D_feature) tensor of features.
            label_embs (torch.Tensor): (L, D_label) tensor of label embeddings.
            
        Returns:
            torch.Tensor: (N, L) tensor of scaled similarity logits.
        """
        feat = self.feature_proj(features)  # (N, D_label)

        # Compute Cosine Similarity Matrix
        features_norm = F.normalize(feat.float(), p=2, dim=1, eps=1e-8)
        label_embs_norm = F.normalize(label_embs.float(), p=2, dim=1, eps=1e-8)
        # (N, D) @ (D, L) -> (N, L)
        logits = torch.mm(features_norm, label_embs_norm.t())

        # Predict offset and scale per label embedding
        offset_scale = self.mlp(label_embs) # (L, 2)
        offset, scale = torch.split(offset_scale, split_size_or_sections=1, dim=1) # (L, 1)
        scale = torch.clamp((self.scale_offset + scale).exp().float(), max=self.max_scale) # (L, 1)

        logits = (logits + offset.t()) * scale.t() # (N, L)
        return logits

class BoundingBoxHead(nn.Module):
    """
    Computes 3D bounding boxes from point clouds by regressing vote centers, clustering 
    foreground points, and decoding dimensions/orientations from aggregated cluster features.
    
    Args:
        feature_dim (int): Dimension of the input point features.
        hidden_dim (int): Hidden dimension size for internal MLPs.
        min_cluster_size (int, optional): Minimum points required to form a valid vote cluster. Defaults to 20.
        dbscan_eps (float, optional): DBSCAN search radius for clustering votes. Defaults to 0.1.
        reinject_xyz (bool, optional): If True, concatenates XYZ coordinates with features before predicting offsets. Defaults to True.
        use_flat_dbscan (bool, optional): If True, uses a flattened 4D space for DBSCAN to cluster all instances across the batch simultaneously. Defaults to False.
        axis_aligned_mode (bool, optional): If True, predicts axis-aligned bounding boxes. Defaults to False.
    """
    def __init__(self, 
                 feature_dim: int, 
                 hidden_dim: int,
                 min_cluster_size: int = 20, 
                 dbscan_eps: float = 0.1,
                 reinject_xyz: bool = True, 
                 use_flat_dbscan: bool = False,
                 axis_aligned_mode: bool = False):
        super().__init__()
        self.reinject_xyz = reinject_xyz
        self.min_cluster_size = min_cluster_size
        self.dbscan_eps = dbscan_eps
        self.use_flat_dbscan = use_flat_dbscan
        self.axis_aligned_mode = axis_aligned_mode
        
        if reinject_xyz:
            in_dim = feature_dim + 3
        else:
            in_dim = feature_dim
        out_dim = 7 if axis_aligned_mode else 9
        self.offset_mlp = FFN(feature_dims=[in_dim, hidden_dim, 3], norm=nn.LayerNorm)
        self.box_pointwise_mlp = FFN(
            feature_dims=[in_dim, 2 * hidden_dim, hidden_dim, in_dim], 
            norm=nn.LayerNorm, 
            include_residual=True
        )
        self.box_prediction_mlp = FFN(feature_dims=[in_dim, hidden_dim, out_dim], norm=nn.LayerNorm)

    @torch.compiler.disable
    def forward(self, batch: dict) -> dict:
        """
        Forward pass for bounding box generation. 
        
        Steps:
        1. Predict spatial vote offsets and compute vote centers.
        2. Filter background points using predicted logits.
        3. Cluster foreground votes using DBSCAN.
        4. Aggregate point features within each cluster (max pooling).
        5. Predict box dimensions, orientation vectors, and IoU logits from aggregated features.
        6. Decode continuous orientation vectors into final geometric boxes.
        
        Args:
            batch (dict): Batch dictionary containing "xyz", "features", "point_offsets", and "detection" dictionary with "logits".
            
        Returns:
            dict: Updated batch dictionary containing:
                  - "detection"->"vote_offsets": Predicted offsets per point.
                  - "detection"->"vote_centers": Spatial location of votes.
                  - "detection"->"foreground_mask": Boolean mask of predicted foreground points.
                  - "detection"->"vote_clusters": Cluster ID per point (-1 for noise).
                  - "detection"->"pred_boxes": Final decoded bounding boxes [x, y, z, w, l, h, (alpha)].
                  - "detection"->"iou_logits": Confidence scores for each predicted box.
                  - "detection"->"pred_classes": Mode predicted class for each final box.
                  - "detection"->"box_sample_indices": List of indices mapping each sample's boxes inside the batch.
        """
        # Compute offsets for all points (to allow loss calculations later)
        if self.reinject_xyz:
            in_feats = torch.cat([batch["xyz"], batch["features"]], dim=1)
        else:
            in_feats = batch["features"]
        vote_offsets = self.offset_mlp(in_feats)
        batch["detection"]["vote_offsets"] = vote_offsets

        # Compute vote centers
        vote_centers = batch["xyz"] + vote_offsets
        batch["detection"]["vote_centers"] = vote_centers

        with torch.no_grad():
            # Compute foreground mask
            logits = F.sigmoid(batch["detection"]["logits"])
            foreground_probability = torch.max(logits, dim=-1).values
            foreground_mask = foreground_probability > 0.45
            batch["detection"]["foreground_mask"] = foreground_mask

            # Compute vote class predictions
            vote_classes = torch.argmax(logits, dim=-1)

            # Apply Clustering
            if self.use_flat_dbscan:
                v_cluster_indices = self._cluster_votes_flat(vote_centers, vote_classes, foreground_mask, batch["point_offsets"])
            else:
                v_cluster_indices = self._cluster_votes(vote_centers, vote_classes, foreground_mask, batch["point_offsets"])
            
            # # Uncomment to visualize the predicted boxes
            # # Note: Please disabe torch.compile when visualizing, as the visualization code contains CPU operations that are not compatible with torch.compile.
            # show_vote_centers = True
            # vc = vote_classes.reshape(-1, 1).clone()
            # vc[~foreground_mask] = -1
            # vc = vc.to("cpu").numpy()
            # class_names = batch["dataset_metadata"].box_label_names
            # points = vote_centers if show_vote_centers else batch["xyz"]

            # print("Visualizing _cluster_votes output...")
            # v_cluster_indices = self._cluster_votes(vote_centers, vote_classes, foreground_mask, batch["point_offsets"])
            # from UniMD3D.tools.misc.visualize import PointCloudViewer
            # PointCloudViewer(
            #     points.to("cpu").numpy(),
            #     color=batch["color"].to("cpu").numpy(), 
            #     normal=batch["normal"].to("cpu").numpy(), 
            #     box=batch["box"].to("cpu").numpy() if "box" in batch else None, 
            #     label=vc, 
            #     instance=v_cluster_indices.reshape(-1, 1).to("cpu").numpy(),
            #     label_names=class_names.copy())
            # breakpoint()
            
            # print("Visualizing _cluster_votes_flat output...")
            # v_cluster_indices_flat = self._cluster_votes_flat(vote_centers, vote_classes, foreground_mask, batch["point_offsets"])
            # from UniMD3D.tools.misc.visualize import PointCloudViewer
            # PointCloudViewer(
            #     points.to("cpu").numpy(),
            #     color=batch["color"].to("cpu").numpy(), 
            #     normal=batch["normal"].to("cpu").numpy(), 
            #     box=batch["box"].to("cpu").numpy() if "box" in batch else None, 
            #     label=vc, 
            #     instance=v_cluster_indices_flat.reshape(-1, 1).to("cpu").numpy(),
            #     label_names=class_names.copy())
            # breakpoint()

            batch["detection"]["vote_clusters"] = v_cluster_indices
        
        # Get vote features and cluster indices (filter out noise points)
        valid_points = foreground_mask.detach().clone()
        valid_points[v_cluster_indices == -1] = False
        v_feats = in_feats[valid_points]
        v_clusters = v_cluster_indices[valid_points]
        v_centers = vote_centers[valid_points]
        v_classes = vote_classes[valid_points]
        
        # Determine the sample ID for each valid point
        with torch.no_grad():
            global_fg_indices = torch.nonzero(valid_points, as_tuple=True)[0]
            sample_ids = torch.searchsorted(batch["point_offsets"], global_fg_indices, right=True) - 1
            batch_size = batch["point_offsets"].numel() - 1

        if (v_clusters.numel() > 0):
            # Sort by clusters
            indices = torch.argsort(v_clusters)
            v_feats = v_feats[indices]
            v_clusters = v_clusters[indices]
            v_centers = v_centers[indices]
            v_classes = v_classes[indices]
            sample_ids = sample_ids[indices]

            # Refine all valid points point-wise
            refined_features = self.box_pointwise_mlp(v_feats)

            # Get counts for each cluster to split the points accordingly for pooling
            unique_cluster_ids, inverse_indices = torch.unique(v_clusters, return_inverse=True)
            num_clusters = unique_cluster_ids.shape[0]

            # Max pool by cluster
            dim_expanded_indices = inverse_indices.unsqueeze(1).expand(-1, refined_features.shape[1])
            group_features = torch.zeros((num_clusters, refined_features.shape[1]), device=v_centers.device, dtype=refined_features.dtype)
            group_features.scatter_reduce_(dim=0, index=dim_expanded_indices, src=refined_features, reduce="amax", include_self=False)

            # Compute cluster centroids
            dim_expanded_indices_xyz = inverse_indices.unsqueeze(1).expand(-1, 3)
            cluster_centroids = torch.zeros((num_clusters, 3), device=v_centers.device, dtype=v_centers.dtype)
            cluster_centroids.scatter_reduce_(dim=0, index=dim_expanded_indices_xyz, src=v_centers, reduce="mean", include_self=False)
            
            # Get the class and sample_id for each cluster using fast boundaries. We calculate the boundaries of each sorted segment 
            # and index the first point in each cluster to get the predicted class and sample_id for the entire cluster 
            # (since all points in a cluster belong to the same instance, they should have the same predicted class and sample_id)
            counts_bincount = torch.bincount(inverse_indices)
            first_indices = torch.cat([torch.tensor([0], device=v_centers.device), counts_bincount.cumsum(0)[:-1]])
            pred_classes = v_classes[first_indices].unsqueeze(-1)
            cluster_sample_ids = sample_ids[first_indices]

            # Group box indices by sample
            boxes_per_sample = torch.bincount(cluster_sample_ids, minlength=batch_size)
            box_sample_indices = self._get_box_sample_indices(num_clusters, v_centers.device, boxes_per_sample, batch_size)
            
            # Predict Bounding Boxes Values:
            #  - If axis_aligned_mode is True: [dx_min, dx_max, dy_min, dy_max, dz_min, dz_max, iou_logits]
            #  - If axis_aligned_mode is False: [dx_min, dx_max, dy_min, dy_max, dz_min, dz_max, sin(2a)ln(q), cos(2a)ln(q), iou_logits]
            bboxes_vals = self.box_prediction_mlp(group_features)
            
            # Compute predicted boxes and iou logits
            iou_logits = bboxes_vals[:, -1].reshape(-1, 1)
            pred_boxes = self._box_pred_to_box(bboxes_vals[:, :-1], cluster_centroids)
        else:
            pred_boxes = torch.empty((0, 7), device=vote_centers.device)
            iou_logits = torch.empty((0, 1), device=vote_centers.device)
            pred_classes = torch.empty((0, 1), dtype=torch.long, device=vote_centers.device)
            box_sample_indices = self._get_box_sample_indices(0, vote_centers.device, batch_size=batch_size)
    
        batch["detection"]["pred_boxes"] = pred_boxes
        batch["detection"]["iou_logits"] = iou_logits
        batch["detection"]["pred_classes"] = pred_classes
        batch["detection"]["box_sample_indices"] = box_sample_indices
        
        return batch

    def _box_pred_to_box(self, bboxes_vals: torch.Tensor, cluster_centroids: torch.Tensor):
        """
        Converts raw network bounding box predictions into final geometric bounding boxes and confidence scores.
        
        The method handles two cases based on the prediction dimensionality:
        1. Axis-Aligned (6 vals): [dx_min, dx_max, dy_min, dy_max, dz_min, dz_max]
        2. Oriented (8 vals): [dx_min, dx_max, dy_min, dy_max, dz_min, dz_max, sin(2a)ln(q), cos(2a)ln(q)]
           where 'a' is the rotation angle (alpha) and 'q' is the aspect ratio (length/width).
           
        Orientation Calculation Logic:
        Predicting rotation angles directly (e.g., [0, pi]) suffers from the "boundary discontinuity" 
        or periodicity problem, where 0 and pi represent the same physical box but have a large numerical 
        distance, causing large loss spikes. 
        
        To elegantly solve this, the network couples the aspect ratio `q` and angle `alpha` into a 2D vector:
            v_y = sin(2 * alpha) * ln(q)
            v_x = cos(2 * alpha) * ln(q)
            
        From these network outputs, we can seamlessly and continuously decode the true geometry:
            aspect ratio `q` = exp(sqrt(v_x^2 + v_y^2))  # The magnitude of the vector
            angle `alpha` = 0.5 * atan2(v_y, v_x)        # The angle of the vector
            
        This representation ensures continuous regression targets regardless of orientation and handles 
        nearly-square boxes beautifully (as ln(1) = 0, meaning the angle output becomes heavily suppressed).
        (Note: This approach is based on MMDet3D's implementation)
        
        Args:
            bboxes_vals (torch.Tensor): Raw network predictions (N, 6) or (N, 8).
            cluster_centroids (torch.Tensor): The 3D centroids of each vote cluster (N, 3).
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 
                - base_bbox: Decoded bounding boxes. (N, 6) [x, y, z, w, l, h] or (N, 7) [.., alpha].
        """
        # If there are no bounding boxes, return empty tensors
        if bboxes_vals.shape[0] == 0:
            box_size = 6 if self.axis_aligned_mode else 7
            return torch.empty((0, box_size), device=bboxes_vals.device)

        dx_min = torch.exp(bboxes_vals[:, 0])
        dx_max = torch.exp(bboxes_vals[:, 1])
        dy_min = torch.exp(bboxes_vals[:, 2])
        dy_max = torch.exp(bboxes_vals[:, 3])
        dz_min = torch.exp(bboxes_vals[:, 4])
        dz_max = torch.exp(bboxes_vals[:, 5])

        # Compute box centers
        x_center = cluster_centroids[:, 0] + (dx_max - dx_min) / 2
        y_center = cluster_centroids[:, 1] + (dy_max - dy_min) / 2
        z_center = cluster_centroids[:, 2] + (dz_max - dz_min) / 2

        if self.axis_aligned_mode:
            # Axis-Aligned Bounding Boxes Case
            base_bbox = torch.stack([
                x_center,
                y_center,
                z_center,
                dx_min + dx_max,
                dy_min + dy_max,
                dz_min + dz_max,
            ], dim=-1)
            return base_bbox
        
        # Oriented Bounding Boxes Case
        theta_1 = bboxes_vals[:, 6]
        theta_2 = bboxes_vals[:, 7]
        
        scale = dx_min + dx_max + dy_min + dy_max
        norm_sq = torch.sqrt(theta_1**2 + theta_2**2 + 1e-8)
        norm_sq = 20.0 - F.softplus(20.0 - norm_sq) # soft upper bound of 20.0
        q = torch.exp(norm_sq)
        alpha = 0.5 * torch.atan2(theta_1, theta_2)
        base_bbox = torch.stack(
            (x_center, y_center, z_center, scale / (1 + q), scale / (1 + q) * q, dz_min + dz_max, alpha), dim=-1)
        return base_bbox

    @torch.compiler.disable
    def _get_box_sample_indices(self, 
                                num_clusters: int, 
                                device: torch.device, 
                                boxes_per_sample: Optional[torch.Tensor] = None, 
                                batch_size: int = 0) -> List[torch.Tensor]:
        """
        Helper method to isolate the generation of box sample indices, avoiding torch compile issues.
        
        Args:
            num_clusters (int): Total number of box clusters in the batch.
            device (torch.device): Device to place the tensors on.
            boxes_per_sample (Optional[torch.Tensor]): Number of boxes in each sample of the batch.
            batch_size (int): Total number of samples in the batch.
            
        Returns:
            List[torch.Tensor]: List of tensors containing box indices for each sample.
        """
        if num_clusters > 0 and boxes_per_sample is not None:
            all_box_indices = torch.arange(num_clusters, device=device)
            return list(torch.split(all_box_indices, boxes_per_sample.tolist()))
        else:
            return [torch.empty((0,), dtype=torch.long, device=device) for _ in range(batch_size)]

    @torch.compiler.disable
    @torch.no_grad()
    def _cluster_votes(self, 
                       v_centers: torch.Tensor, 
                       v_classes: torch.Tensor, 
                       foreground_mask: torch.Tensor, 
                       point_offsets: torch.Tensor,
                       min_cluster_size: int = None,
                       eps: float = None) -> torch.Tensor:
        """
        Clusters predicted vote centers to form object proposals using cuML's GPU DBSCAN.
        Clustering is performed sample-by-sample and class-by-class sequentially.
        
        Args:
            v_centers (torch.Tensor): Predicted vote centers (N, 3).
            v_classes (torch.Tensor): Predicted semantic class for each point (N,).
            foreground_mask (torch.Tensor): Boolean mask of valid foreground points (N,).
            point_offsets (torch.Tensor): Offsets defining the boundaries between different samples in the batch.
            min_cluster_size (int, optional): Minimum number of points in a cluster. Defaults to self.min_cluster_size.
            eps (float, optional): DBSCAN search radius. Defaults to self.dbscan_eps.
            
        Returns:
            torch.Tensor: Tensor of shape (N,) containing unique cluster IDs per point.
                          Noise points (or background) are assigned -1.
        """
        min_cluster_size = self.min_cluster_size if min_cluster_size is None else min_cluster_size
        eps = self.dbscan_eps if eps is None else eps

        # Initialize the unified cluster indices array with -1 (noise)
        assert v_centers.shape[0] == v_classes.shape[0] == foreground_mask.shape[0], \
            "Vote centers, class predictions, and foreground mask must have the same number of points"
        
        num_points = v_centers.shape[0]
        cluster_indices = torch.full((num_points,), -1, dtype=torch.long, device=v_centers.device)
        unique_classes = torch.unique(v_classes)
        cluster_id_offset = 0

        # Compute the global indices of the foreground points
        global_fg_indices = torch.nonzero(foreground_mask, as_tuple=True)[0]

        for i in range(point_offsets.numel()-1):
            # Compute the global indices of the foreground points in the current sample
            s_fg_mask = (global_fg_indices >= point_offsets[i]) & (global_fg_indices < point_offsets[i+1])
            s_global_indices = global_fg_indices[s_fg_mask]

            s_v_centers = v_centers[s_global_indices]
            s_v_classes = v_classes[s_global_indices]

            for cls in unique_classes:
                # Get points belonging to the class
                cls_mask = (s_v_classes == cls)
                cls_global_indices = s_global_indices[cls_mask]
                if cls_global_indices.shape[0] < min_cluster_size:
                    continue
                cls_centers = s_v_centers[cls_mask].contiguous().float()

                # Initialize and fit DBSCAN
                clusterer = cucluster.DBSCAN(eps=eps, min_samples=min_cluster_size, max_mbytes_per_batch=4096)
                cls_labels = clusterer.fit_predict(cls_centers)
                
                # Convert back to a torch tensor
                if isinstance(cls_labels, cp.ndarray):
                    # Using DLPack to avoid CPU roundtrip
                    cls_labels_torch = torch.from_dlpack(cls_labels).long()
                else:
                    cls_labels_torch = torch.as_tensor(cls_labels, device=v_centers.device, dtype=torch.long)
                    
                # Apply the offset to non-noise clusters to keep them unique across classes and samples
                valid_cluster_mask = (cls_labels_torch >= 0)
                if valid_cluster_mask.any():
                    shifted_labels = cls_labels_torch[valid_cluster_mask] + cluster_id_offset
                    valid_global_indices = cls_global_indices[valid_cluster_mask]
                    cluster_indices[valid_global_indices] = shifted_labels
                    cluster_id_offset = shifted_labels.max().item() + 1
        return cluster_indices

    @torch.compiler.disable
    @torch.no_grad()
    def _cluster_votes_flat(self, 
                       v_centers: torch.Tensor, 
                       v_classes: torch.Tensor, 
                       foreground_mask: torch.Tensor, 
                       point_offsets: torch.Tensor,
                       min_cluster_size: int = None,
                       eps: float = None) -> torch.Tensor:
        """
        Optimized version of `_cluster_votes` that clusters the entire batch simultaneously 
        with a single DBSCAN call by lifting 3D points into a disjoint 4D space.
        
        The 4D coordinate embeds the sample index and predicted class ID as a large, 
        distinct shift, mathematically guaranteeing that points from different samples 
        or different classes are too far apart to cluster together, despite sharing a single DBSCAN fit.
        
        Args:
            v_centers (torch.Tensor): Predicted vote centers (N, 3).
            v_classes (torch.Tensor): Predicted semantic class for each point (N,).
            foreground_mask (torch.Tensor): Boolean mask of valid foreground points (N,).
            point_offsets (torch.Tensor): Offsets defining batch sample boundaries.
            min_cluster_size (int, optional): Minimum number of points in a cluster. Defaults to self.min_cluster_size.
            eps (float, optional): DBSCAN search radius. Defaults to self.dbscan_eps.
            
        Returns:
            torch.Tensor: Tensor of shape (N,) containing unique cluster IDs per point (-1 for noise).
        """
        min_cluster_size = self.min_cluster_size if min_cluster_size is None else min_cluster_size
        eps = self.dbscan_eps if eps is None else eps

        # Initialize the unified cluster indices array with -1 (noise)
        assert v_centers.shape[0] == v_classes.shape[0] == foreground_mask.shape[0], \
            "Vote centers, class predictions, and foreground mask must have the same number of points"
        
        num_points = v_centers.shape[0]
        cluster_indices = torch.full((num_points,), -1, dtype=torch.long, device=v_centers.device)
        
        # Compute the global indices of the foreground points
        global_fg_indices = torch.nonzero(foreground_mask, as_tuple=True)[0]
        
        if global_fg_indices.shape[0] < min_cluster_size:
            return cluster_indices
        fg_centers = v_centers[global_fg_indices]
        fg_classes = v_classes[global_fg_indices]
        
        # Determine which sample (batch index) each foreground point belongs to
        sample_ids = torch.searchsorted(point_offsets, global_fg_indices, right=True) - 1
        
        # Create a unique group ID combining (sample_id, fg_class)
        MAX_CLASSES = fg_classes.max().item() + 1
        group_ids = (sample_ids * MAX_CLASSES) + fg_classes
        
        # Add a 4th dimension to the centers to encode the group ID, which ensures that points from different groups 
        # will be separated in the clustering space. We multiply by a constant to ensure separation.
        GROUP_OFFSET_SHIFT = 1.0
        group_offsets = (group_ids.float() * GROUP_OFFSET_SHIFT).unsqueeze(-1)
        shifted_centers_4d = torch.cat([fg_centers, group_offsets], dim=-1)
        
        # Run DBSCAN ONCE on the completely flattened, 4D space
        clusterer = cucluster.DBSCAN(eps=eps, min_samples=min_cluster_size, max_mbytes_per_batch=4096)
        shifted_centers_contiguous = shifted_centers_4d.contiguous().float()
        labels = clusterer.fit_predict(shifted_centers_contiguous, out_dtype=np.int64)
        
        # Convert back and map directly to global indices
        if isinstance(labels, cp.ndarray):
            labels_torch = torch.from_dlpack(labels).long()
        else:
            labels_torch = torch.as_tensor(labels, device=v_centers.device, dtype=torch.long)
             
        # valid non-noise points
        valid_mask = labels_torch >= 0
        
        if valid_mask.any():
            valid_global_indices = global_fg_indices[valid_mask]
            valid_labels = labels_torch[valid_mask]
            cluster_indices[valid_global_indices] = valid_labels
            
        return cluster_indices

class DetectionHead(nn.Module):
    """
    Detection head that computes object class predictions and localizes points to bounding boxes.

    Args:
        input_dim (int): Dimension of the input point features.
        embedding_dim (int): Dimension of the label embeddings.
        hidden_dim (int): Hidden dimension for the MLP inside the segmentor.
        temperature (float, optional): Initial temperature (scale) for cosine similarities. Defaults to 0.05.
        min_temp (float, optional): Minimum allowed temperature. Defaults to 0.01.
        class_pred_loss (nn.Module, optional): Loss function for class prediction. Defaults to SigmoidFocalLoss if None.
        offset_reg_loss (nn.Module, optional): Loss function for offset prediction. Defaults to SmoothL1Loss if None.
        box_loss (Union[None, nn.Module, List[nn.Module]], optional): Loss function(s) for bounding box regression. Can be a single loss module or a list of modules.
        iou_score_loss (nn.Module, optional): Loss function for IoU score prediction. Defaults to SmoothL1Loss if None.
        class_pred_loss_weight (float, optional): Weight for class prediction loss. Defaults to 1.0.
        offset_reg_loss_weight (float, optional): Weight for offset regression loss. Defaults to 6.0.
        box_loss_weight (float, optional): Weight for bounding box regression loss. Defaults to 0.5.
        iou_score_loss_weight (float, optional): Weight for IoU score prediction loss. Defaults to 15.0.
        iou_thresh (float, optional): IoU threshold for NMS. Defaults to 0.25.
        iou_target_min (float, optional): Minimum IoU target value for score scaling. Defaults to 0.25.
        iou_target_max (float, optional): Maximum IoU target value for score scaling. Defaults to 0.75.
        axis_aligned_mode (bool, optional): If True, predicts axis-aligned bounding boxes. Defaults to False.
    """
    def __init__(self,
                 input_dim: int,
                 embedding_dim: int, 
                 hidden_dim: int,
                 temperature: float = 0.05,
                 min_temp: float = 0.01,
                 class_pred_loss = None,
                 offset_reg_loss = None,
                 box_loss = None,
                 iou_score_loss = None,
                 class_pred_loss_weight: float = 1.0,
                 offset_reg_loss_weight: float = 6.0,
                 box_loss_weight: float = 0.5,
                 iou_score_loss_weight: float = 15.0,
                 iou_thresh: float = 0.25,
                 iou_target_min: float = 0.25,
                 iou_target_max: float = 0.75,
                 axis_aligned_mode: bool = False):
        super().__init__()    
        self.segmentor = Segmentor(input_dim, embedding_dim, hidden_dim, temperature, min_temp)
        self.bbox_head = BoundingBoxHead(input_dim, hidden_dim, axis_aligned_mode=axis_aligned_mode)
        self.iou_thresh = iou_thresh
        self.iou_target_min = iou_target_min
        self.iou_target_max = iou_target_max
        self.axis_aligned_mode = axis_aligned_mode
        
        # Store loss weights
        self.class_pred_loss_weight = class_pred_loss_weight
        self.offset_reg_loss_weight = offset_reg_loss_weight
        self.box_loss_weight = box_loss_weight
        self.iou_score_loss_weight = iou_score_loss_weight

        # Initialize Losses
        self.class_pred_loss = class_pred_loss if class_pred_loss is not None else SigmoidFocalLoss(alpha=0.25, gamma=2.0, reduction='sum')
        self.offset_reg_loss = offset_reg_loss if offset_reg_loss is not None else nn.SmoothL1Loss(reduction='mean')
        
        if box_loss is not None:
            if isinstance(box_loss, list):
                self.box_loss = nn.ModuleList(box_loss)
            else:
                self.box_loss = nn.ModuleList([box_loss])
        else:
            if axis_aligned_mode:
                default_box_loss = AxisAlignedIoU3DLoss(mode='iou', reduction='mean')
            else:
                default_box_loss = RotatedIoU3DLoss(mode='iou', reduction='mean')
            self.box_loss = nn.ModuleList([default_box_loss])
            
        self.iou_score_loss = iou_score_loss if iou_score_loss is not None else nn.SmoothL1Loss(reduction='mean')

    def forward(self, batch: dict) -> dict:
        """
        Computes the class-wise similarity logits for each point and bounding boxes.

        Args:
            batch (dict): Batch dictionary containing "features", "label_embeddings", "xyz", and others.

        Returns:
            dict: The updated batch dictionary with "detection" key containing "logits" and bounding box predictions.
        """
        features = batch["features"]
        label_embs = batch["dataset_metadata"].box_label_embeddings

        # Compute class-wise logits
        logits = self.segmentor(features, label_embs) # (N, L)
        batch["detection"] = {"logits": logits}

        # Compute Bounding Boxes
        batch = self.bbox_head(batch)

        return batch

    @torch.no_grad()
    def predict(self, batch: dict, return_probs: bool = False) -> dict:
        """
        Computes the final point class predictions and background probabilities, and 
        applies Non-Maximum Suppression (NMS) on the predicted 3D bounding boxes.

        Args:
            batch (dict): Batch dictionary post forward pass containing "logits", 
                          "pred_boxes", "iou_logits", "pred_classes", and "box_sample_indices".
            return_probs (bool, optional): If True, returns class probabilities instead of 
                                           discrete labels for points. Defaults to False.

        Returns:
            dict: The updated batch dictionary with "point_predictions" and "background_prob" 
                  appended to "detection", along with NMS outputs for bounding boxes:
                  "nms_boxes", "nms_box_counts", and "nms_box_offsets".
        """
        logits = batch["detection"]["logits"]
        
        if return_probs:
            batch["detection"]["point_predictions"] = F.softmax(logits, dim=-1)
        else:
            batch["detection"]["point_predictions"] = torch.argmax(logits, dim=-1)
        
        # (N,) of 0-1 values indicating background probability
        max_probs = torch.max(F.sigmoid(logits), dim=-1).values
        batch["detection"]["background_prob"] = 1.0 - max_probs

        # Compute Non-Maximum Suppression (NMS) on predicted bounding boxes
        pred_boxes = batch["detection"]["pred_boxes"] # (M, 6 or 7)
        pred_classes = batch["detection"]["pred_classes"] # (M, 1)
        iou_logits = batch["detection"]["iou_logits"] # (M, 1)
        iou_scores = torch.sigmoid(iou_logits) # (M, 1)
        box_sample_indices = batch["detection"]["box_sample_indices"] # (B,)

        if self.axis_aligned_mode:
            # Pad [x, y, z, w, l, h] with a column of 0s for alpha to use oriented NMS natively
            # TODO: Could switch to axis aligned nms in the future to save computation, but this works
            pred_boxes = torch.cat([pred_boxes, pred_boxes.new_zeros((pred_boxes.shape[0], 1))], dim=-1)

        combined_boxes = torch.cat([pred_boxes, pred_classes, iou_scores], dim=-1)

        nms_boxes = []
        nms_box_counts = []

        for sample_indices in box_sample_indices:
            if sample_indices.numel() == 0:
                nms_box_counts.append(0)
                continue

            sample_boxes = combined_boxes[sample_indices]

            # Sort boxes by score
            sample_scores, indices = torch.sort(sample_boxes[:, -1], descending=True)
            sample_boxes = sample_boxes[indices]

            counts = 0
            unique_classes = torch.unique(sample_boxes[:, -2])
            for class_id in unique_classes:
                class_mask = sample_boxes[:, -2] == class_id
                class_boxes = sample_boxes[class_mask]

                keep_indices = nms3d_oriented(class_boxes[:, :-2], class_boxes[:, -1], self.iou_thresh)
                
                nms_boxes.append(class_boxes[keep_indices])
                counts += len(keep_indices)

            nms_box_counts.append(counts)
            
        if len(nms_boxes) > 0:
            nms_boxes = torch.cat(nms_boxes, dim=0)
        else:
            nms_boxes = pred_boxes.new_zeros((0, pred_boxes.shape[1]))
        nms_box_counts = torch.tensor(nms_box_counts, dtype=torch.long, device=pred_boxes.device)
        nms_box_offsets = torch.cat([
            torch.zeros(1, device=pred_boxes.device, dtype=torch.long), 
            nms_box_counts.cumsum(dim=0)
        ], dim=0)

        # # Uncomment to visualize the predicted boxes
        # # Note: Please disabe torch.compile when visualizing, as the visualization code contains CPU operations that are not compatible with torch.compile.
        # print("Visualizing predicted boxes...")
        # from UniMD3D.tools.misc.visualize import PointCloudViewer
        # from UniMD3D.tools.eval.box import pred_to_gt_format
        # PointCloudViewer(
        #     batch["xyz"].to("cpu").numpy(),
        #     color=batch["color"].to("cpu").numpy(), 
        #     normal=batch["normal"].to("cpu").numpy(), 
        #     box=pred_to_gt_format(nms_boxes.to("cpu").numpy()),
        #     instance=batch["instance"].reshape(-1, 1).to("cpu").numpy() if "instance" in batch else None,
        #     label_names=batch["dataset_metadata"].box_label_names.copy())
        # breakpoint()

        batch["detection"]["nms_boxes"] = nms_boxes
        batch["detection"]["nms_box_counts"] = nms_box_counts
        batch["detection"]["nms_box_offsets"] = nms_box_offsets

        return batch

    def loss(self, batch: dict) -> dict:
        """
        Computes the detection head loss including class prediction loss.

        Args:
            batch (dict): Batch dictionary post forward pass containing "logits".

        Returns:
           dict: The updated batch dictionary with "loss" and "component_losses" appended 
                  to "detection".
        """
        logits = batch["detection"]["logits"]
        component_losses = {}

        # Compute box assignments
        box_assignments = self._compute_box_assignments(batch)
        batch["detection"]["box_assignments"] = box_assignments

        # Compute class prediction loss. This loss is used to train the pointwise classification head which is used to 
        # filter out background points.
        targets = self._compute_class_targets(batch).float()
        class_pred_loss = self.class_pred_loss(logits, targets)
        # Scale loss by the number of positive points to avoid over-weighting background points
        num_positives = torch.clamp(targets.sum(), min=1.0)
        class_pred_loss = class_pred_loss / num_positives
        component_losses["pointwise_classification"] = self.class_pred_loss_weight * class_pred_loss

        # Compute the offset loss
        pred_offsets, target_offsets = self._extract_pred_and_target_offsets(batch)
        offset_reg_loss = self.offset_reg_loss(pred_offsets, target_offsets)
        component_losses["offset_regression"] = self.offset_reg_loss_weight * offset_reg_loss

        target_boxes, target_box_indices = self._compute_pred_and_target_boxes(batch)
        if target_boxes.numel() != 0 and target_box_indices.numel() != 0:
            # Compute the box loss
            pred_boxes = batch["detection"]["pred_boxes"]
            if pred_boxes.shape[0] != target_box_indices.numel():
                raise ValueError("Number of predicted boxes does not match number of target box indices")
            matched_box_mask = target_box_indices >= 0
            if matched_box_mask.any():
                target_per_pred_boxes = target_boxes[target_box_indices[matched_box_mask]][:, :-1]
                matched_pred_boxes = pred_boxes[matched_box_mask]
                total_box_loss = torch.tensor(0.0, device=target_boxes.device)
                for loss_fn in self.box_loss:
                    total_box_loss += loss_fn(matched_pred_boxes, target_per_pred_boxes)
                box_loss = self.box_loss_weight * total_box_loss
            else:
                box_loss = torch.tensor(0.0, device=target_boxes.device)

            # Compute the iou score loss
            iou_logits = batch["detection"]["iou_logits"]
            pred_classes = batch["detection"]["pred_classes"]
            iou_score_targets = self._compute_iou_score_targets(target_boxes, target_box_indices, pred_boxes, pred_classes)
            iou_score_loss = self.iou_score_loss_weight * self.iou_score_loss(torch.sigmoid(iou_logits), iou_score_targets)
        else:
            box_loss = torch.tensor(0.0, device=target_boxes.device)
            iou_score_loss = torch.tensor(0.0, device=target_boxes.device)   
        component_losses["box"] = box_loss
        component_losses["iou_score"] = iou_score_loss

        batch["detection"]["loss"] = class_pred_loss + offset_reg_loss + box_loss + iou_score_loss
        batch["detection"]["component_losses"] = component_losses

        return batch

    @torch.no_grad()
    def _compute_box_assignments(self, batch: dict) -> torch.Tensor:
        """
        Computes the box assignments for each point.

        Args:
            batch (dict): Batch containing point/box data. Key requirements:
                          - Option 1 (preferred): "instance" (N, 1) and "box_instance" (M, max_inst).
                          - Option 2 (approximate): "xyz" (N, 3), "box" (M, 11), 
                            "point_offsets", and "box_offsets". Optionally "label" (N, 1) 
                            for label filtering.

        Returns:
            torch.Tensor: Tensor of shape (N,) with the index of the box that each point belongs to.
                          -1 indicates that the point does not belong to any box.
        """
        if "instance" in batch and "box_instance" in batch:
            # If instance data is available, we can use it to compute the box assignments
            instance = batch["instance"]
            box_instance = batch["box_instance"]

            if instance.shape[0] == 0 or box_instance.shape[0] == 0:
                return torch.full((instance.shape[0],), -1, dtype=torch.long, device=instance.device)
            
            max_id = max(instance.max().item(), box_instance.max().item())
            lookup_table = torch.full((max_id + 1,), -1, dtype=torch.long, device=instance.device)
            B = box_instance.shape[0]
            lookup_table[box_instance.flatten()] = torch.arange(B, device=instance.device)
            point_box_idx = lookup_table[instance.flatten()]
            return point_box_idx
        else:
            # If instance data is not available, we can approximately compute assignments by
            # assigning points to the box that contains the point. If multiple boxes contain the point,
            # we assign the point to the box with the smallest volume.
            assert "xyz" in batch and "box" in batch, "Need to have xyz and box in batch to compute box assignments"
            xyz = batch["xyz"]
            box = batch["box"]

            if box.shape[0] == 0:
                return torch.full((xyz.shape[0],), -1, dtype=torch.long, device=xyz.device)

            # Compute rotation matrices
            qx, qy, qz, qw = box[:, 0], box[:, 1], box[:, 2], box[:, 3]
            R = torch.stack([
                1 - 2*(qy**2 + qz**2), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw),
                2*(qx*qy + qz*qw),     1 - 2*(qx**2 + qz**2), 2*(qy*qz - qx*qw),
                2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx**2 + qy**2)
            ], dim=1).view(-1, 3, 3)  # (M, 3, 3)
            centers = box[:, 4:7]     # (M, 3)
            sizes = box[:, 7:10]      # (M, 3)
            box_classes = box[:, 10]  # (M,)
            volumes = sizes[:, 0] * sizes[:, 1] * sizes[:, 2] # (M,)

            point_box_idx = []
            p_offsets = batch['point_offsets']
            b_offsets = batch['box_offsets']
            device = xyz.device
            assert p_offsets.numel() == b_offsets.numel(), "point_offsets and box_offsets must have the same length"
            for i in range(p_offsets.numel() - 1):
                p_slice = slice(p_offsets[i], p_offsets[i+1])
                b_slice = slice(b_offsets[i], b_offsets[i+1])
                points = xyz[p_slice]
                boxes = box[b_slice]

                N = points.shape[0]
                B = boxes.shape[0]
                
                if N == 0 or B == 0:
                    point_box_idx.append(torch.full((N,), -1, dtype=torch.long, device=device))
                    continue
                
                # Transform points to box space
                delta = points.unsqueeze(1) - centers[b_slice].unsqueeze(0) # (N, B, 3)

                # Apply inverse rotation (R^T) to get points in local axis-aligned frame.
                # We use einsum for efficient batch matrix multiplication.
                # 'nmj' = delta (N, B, 3)
                # 'mji' = R (B, 3, 3). 'ji' takes the transpose implicitly to map to 'nmi'
                local_points = torch.einsum('nmj,mji->nmi', delta, R[b_slice])   # (N, B, 3)
    
                # Check if local points fall within [-size/2, size/2]
                half_sizes = (sizes[b_slice] / 2.0).unsqueeze(0)  # (1, B, 3)
                is_inside = (local_points >= -half_sizes) & (local_points <= half_sizes)
                is_inside = is_inside.all(dim=-1) # (N, B)

                # Apply label filtering if labels are available
                if "label" in batch:
                    # Note that we compare the input labels with the box classes in the input index space (same space so okay)
                    valid_labels = batch["label"][p_slice] == box_classes[b_slice].unsqueeze(0)
                    is_inside = is_inside & valid_labels
                
                # Expand volumes to (N, M) to match the boolean mask
                expanded_volumes = volumes[b_slice].unsqueeze(0).expand(N, B).clone()
                # Assign infinity volume to boxes where the point is NOT inside
                expanded_volumes[~is_inside] = float('inf')
                # Find the box with the minimum volume for each point
                min_volumes, assigned_idx = torch.min(expanded_volumes, dim=-1)
                assigned_idx += b_offsets[i]
                assigned_idx[min_volumes == float('inf')] = -1
                point_box_idx.append(assigned_idx)

            return torch.cat(point_box_idx, dim=0)

    @torch.no_grad()
    def _compute_class_targets(self, batch: dict) -> torch.Tensor:
        """
        Computes the target NxL matrix for class-wise binary cross-entropy loss.
        The output is a binary matrix where 1 indicates that the point belongs to the class,
        and 0 otherwise.

        Args:
            batch (dict): Batch containing point/box data and assignments.

        Returns:
            torch.Tensor: Tensor of shape (N, L) with class targets.
        """
        metadata = batch["dataset_metadata"]
        if metadata.detection_filter is not None:
            L = metadata.detection_filter.valid_mask.sum().item()
        else:
            L = metadata.labels.length
        if "label" in batch:
            # This is the simplest case, where we have the ground truth segmentation labels for each point.
            # We can compute the class targets by one-hot encoding the labels, and filtering out the ignored classes.
            labels, _= metadata.input_to_box_idx(batch["label"]) # (N, 1)
            one_hot = F.one_hot(labels.flatten(), num_classes=L+1) # (N, L+1)
            return one_hot[:, :-1] # (N, L)
        
        # If there is no "label" in the batch, we need to compute the class targets by using the box 
        # assignments computed in the previous step.
        box_assignments = batch["detection"]["box_assignments"] # (N,)
        box_labels_orig = batch["box"][:, -1].long() # (M,)
        box_labels, _ = metadata.input_to_box_idx(box_labels_orig) # (M,)

        N = box_assignments.shape[0]
        result = torch.zeros((N, L+1), dtype=torch.long, device=box_assignments.device)
        in_box = box_assignments >= 0
        result[in_box, box_labels[box_assignments[in_box]]] = 1
        return result[:, :-1] # (N, L)

    def _extract_pred_and_target_offsets(self, batch: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extracts the predicted and target offsets for valid foreground boxes.

        Args:
            batch (dict): Batch dictionary containing "detection" with "box_assignments" and "vote_offsets",
                          as well as "box" and "xyz".

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing predicted offsets and target offsets.
        """
        with torch.no_grad():
            box_assignments = batch["detection"]["box_assignments"] # (N,)
            valid_box_mask = box_assignments >= 0
            valid_box_assignments = box_assignments[valid_box_mask] # (N_valid,)

        if valid_box_assignments.shape[0] == 0:
            return torch.zeros((0, 3), device=box_assignments.device), torch.zeros((0, 3), device=box_assignments.device)

        pred_offsets = batch["detection"]["vote_offsets"][valid_box_mask] # (N_valid, 3)
        with torch.no_grad():
            target_centers = batch["box"][valid_box_assignments, 4:7] # (N_valid, 3)
            target_point_xyz = batch['xyz'][valid_box_mask] # (N_valid, 3)
            target_offsets = target_centers - target_point_xyz # (N_valid, 3)

        return pred_offsets, target_offsets

    @torch.no_grad()
    def _compute_pred_and_target_boxes(self, batch: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Determines the target box for each predicted box based on shared points.
        
        This function handles the assignment of ground truth target boxes to predicted boxes.
        Each predicted box is assigned the index of the target box that shares the most common 
        points with its cluster. Prediction boxes sharing no valid points with any target box 
        are assigned a target_box index of -1.
        
        Args:
            batch (dict): Batch dictionary containing "box", and detection outputs "pred_boxes", 
                          "box_assignments", and "vote_clusters".
                          
        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - target_boxes (torch.Tensor): The ground truth boxes in target format, shape (M, 8).
                - target_box_indices (torch.Tensor): Tensor of shape (num_preds,) containing the target 
                  box index assigned to each predicted box. Unmatched boxes receive an index of -1.
        """
        # Get the target boxes
        target_boxes = self._convert_gt_to_box(batch["box"])
        
        # Match the predicted boxes to the target boxes
        with torch.no_grad():
            box_assignments = batch["detection"]["box_assignments"] # (N,)
            cluster_indices = batch["detection"]["vote_clusters"] # (N,)
            
            valid_mask = cluster_indices >= 0
            valid_cluster_indices = cluster_indices[valid_mask]
            valid_box_assignments = box_assignments[valid_mask]
            
            unique_c, inv_c = torch.unique(valid_cluster_indices, return_inverse=True)
            num_clusters = unique_c.shape[0]
            B = target_boxes.shape[0]
            
            if num_clusters == 0:
                target_box_indices = torch.empty((0,), dtype=torch.long, device=cluster_indices.device)
            elif B == 0:
                target_box_indices = torch.full((num_clusters,), -1, dtype=torch.long, device=cluster_indices.device)
            else:
                valid_b_mask = valid_box_assignments >= 0
                c_valid = inv_c[valid_b_mask]
                b_valid = valid_box_assignments[valid_b_mask]
                
                # Use bincount to compute the frequencies of each (cluster, target_box) pair
                flat_indices = c_valid * B + b_valid
                counts = torch.bincount(flat_indices, minlength=num_clusters * B)
                counts = counts.view(num_clusters, B)
                
                max_counts, best_box_indices = torch.max(counts, dim=1)
                
                # Assign -1 if the maximum count is 0 (i.e. no target boxes share points with this prediction)
                target_box_indices = torch.where(max_counts > 0, best_box_indices, torch.full_like(best_box_indices, -1))
                
        return target_boxes, target_box_indices

    @torch.no_grad()
    def _convert_gt_to_box(self, bbox_gt):
        """
        Convert boxes in ground-truth format (rot_x, rot_y, rot_z, rot_w, x, y, z, size_x, size_y, size_z, class_idx)
        to target format (x, y, z, size_x, size_y, size_z, theta, class_idx).

        Expects `bbox_gt` of shape (M, 11), with each row in the format:
            [rot_x, rot_y, rot_z, rot_w, x, y, z, size_x, size_y, size_z, class_idx]

        Returns:
            Tensor of shape (M, 8): [x, y, z, size_x, size_y, size_z, theta, class_idx]
            where theta is the yaw angle in [-pi/2, pi/2].
        """
        if bbox_gt.numel() == 0:
            return bbox_gt.new_empty((0, 8))

        b = bbox_gt.float()
        q = b[:, :4]
        centers = b[:, 4:7]
        sizes = b[:, 7:10]

        # yaw = atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)) computed from quaternion (qx,qy,qz,qw)
        t0 = 2.0 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1])
        t1 = 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)
        yaw = torch.atan2(t0, t1)

        # Fold yaw into [-pi/2, pi/2]
        pi = torch.pi if hasattr(torch, "pi") else torch.acos(torch.tensor(-1.0, device=b.device))
        half = pi / 2
        yaw = torch.where(yaw > half, yaw - pi, yaw)
        yaw = torch.where(yaw <= -half, yaw + pi, yaw)

        return torch.cat((centers, sizes, yaw.unsqueeze(1), b[:, 10].unsqueeze(1)), dim=1)

    @torch.no_grad()
    def _compute_iou_score_targets(self, 
                                   target_boxes: torch.Tensor, 
                                   target_indices: torch.Tensor, 
                                   pred_boxes: torch.Tensor,
                                   pred_classes: torch.Tensor) -> torch.Tensor:
        """
        Computes the target IoU score for each predicted box.
        
        For each predicted box, if it is assigned a valid target box (index >= 0) and its 
        predicted class matches the target box's class, the target IoU score is the 3D IoU 
        between the predicted and target boxes. Otherwise, the target IoU score is 0.
        
        Args:
            target_boxes (torch.Tensor): Ground truth boxes in target format, shape (M, 8).
                The format is [x, y, z, w, l, h, theta, class_idx].
            target_indices (torch.Tensor): Target box index assigned to each predicted box, 
                shape (N,). An index of -1 indicates no assigned target box.
            pred_boxes (torch.Tensor): Predicted boxes, shape (N, 7).
                The format is [x, y, z, w, l, h, alpha].
            pred_classes (torch.Tensor): Predicted class for each predicted box, shape (N, 1).
            
        Returns:
            torch.Tensor: Target IoU scores for each predicted box, shape (N, 1).
        """
        N = pred_boxes.shape[0]
        iou_targets = torch.zeros((N, 1), device=pred_boxes.device, dtype=pred_boxes.dtype)
        
        if N == 0 or target_boxes.shape[0] == 0:
            return iou_targets
            
        valid_mask = target_indices >= 0
        if not valid_mask.any():
            return iou_targets
            
        valid_target_indices = target_indices[valid_mask]
        valid_target_boxes = target_boxes[valid_target_indices] # (N_valid, 8)
        
        target_classes = valid_target_boxes[:, 7].unsqueeze(1).long() # (N_valid, 1)
        valid_pred_classes = pred_classes[valid_mask].long() # (N_valid, 1)
        
        class_match_mask = (target_classes == valid_pred_classes).squeeze(1) # (N_valid,)
        
        if not class_match_mask.any():
            return iou_targets
            
        # Calculate 3D IoU using the appropriate IoU method (boxes won't have the class at the end)
        if self.bbox_head.axis_aligned_mode:
            # Get the subset of boxes where the class matches
            matched_target_boxes = valid_target_boxes[class_match_mask][:, :-2] # (N_matched, 6)
            matched_pred_boxes = pred_boxes[valid_mask][class_match_mask] # (N_matched, 6)
            iou_scores = AxisAlignedIoU3DLoss.diff_iou_3d(matched_pred_boxes, matched_target_boxes) # (N_matched,)
        else:
            # Get the subset of boxes where the class matches
            matched_target_boxes = valid_target_boxes[class_match_mask][:, :-1] # (N_matched, 7)
            matched_pred_boxes = pred_boxes[valid_mask][class_match_mask] # (N_matched, 7)
            iou_scores = RotatedIoU3DLoss.diff_iou_rotated_3d(matched_pred_boxes, matched_target_boxes) # (N_matched,)
        
        # Smooth and normalize the 3D IoU scores mapping them to the standard [0, 1] range.
        iou_scores = (iou_scores - self.iou_target_min) / (self.iou_target_max - self.iou_target_min)
        
        # Map these scores back to the original N-sized tensor
        combined_mask = valid_mask.clone()
        combined_mask[valid_mask] = class_match_mask
        
        iou_targets[combined_mask, 0] = iou_scores
        
        # Ensure values are strictly between 0 and 1, and handle potential NaNs
        iou_targets = torch.nan_to_num(iou_targets, nan=0.0)
        iou_targets = torch.clamp(iou_targets, min=0.0, max=1.0)
        
        return iou_targets

if __name__ == "__main__":
    from UniMD3D.config.datasets.in_domain.debug.debug import *
    
    from UniMD3D.models.framework.vie.version2 import VariedInputEncoder
    vie = VariedInputEncoder(
        field_dims=mixed_dataset.field_dims, 
        proj_dim=32,
        output_dim=64,
        add_depth = False,
        xyz_fuse_strategy = 'concat',
        norm_before_proj = True,
        use_shift = False
    )
    detection_head = DetectionHead(
        input_dim=64,
        embedding_dim=512,
        hidden_dim=256,
        axis_aligned_mode=True
    )

    for batch in dataloader:
        # Process one batch of data to test the classifier
        batch = vie(batch)
        print("Features shape: ", batch["features"].shape)
        print("Label embeddings shape: ", batch["dataset_metadata"].box_label_embeddings.shape)
        
        # 1. Run Forward to modify batch with logits and confidence
        batch = detection_head(batch)
        logits = batch["detection"]["logits"]
        print("Logits shape:", logits.shape)

        # 2. Run Predict to modify batch with predictions
        batch = detection_head.predict(batch)
        predictions = batch["detection"]["point_predictions"]
        print("Predictions: ", predictions.shape)
        
        batch = detection_head.predict(batch, return_probs=True)
        predictions_probs = batch["detection"]["point_predictions"]
        print("Predictions with probs: ", predictions_probs.shape)
        
        # 3. Compute Loss to modify batch with loss
        batch = detection_head.loss(batch)
        loss_val = batch["detection"]["loss"]
        print("Loss: ", loss_val)
        
        break