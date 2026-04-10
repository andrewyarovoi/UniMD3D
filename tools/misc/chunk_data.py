import numpy as np
from scipy.spatial.transform import Rotation as R
import logging
import torch
import math

def chunk_pointcloud(pc: np.ndarray, chunk_size: int):
    """
    GPU-accelerated chunking of a point cloud into overlapping chunks. This function will
    attempt to produce chunks of approximately `chunk_size` points each, with overlapping regions
    to help with context.

    Args:
        pc (np.ndarray): Point cloud of shape (N, 3).
        chunk_size (int): Approximate number of points per chunk.

    Returns:
        List of tuples: [(indices, mask), ...] mapping points into original pc, where indices are 
        the point indices in the original point cloud, and mask is a boolean array indicating
        which points are inside the core region of the chunk (non-overlapping).
    """
    # Detect device
    if torch.cuda.is_available():
        device_name = 'cuda'
        total_memory = torch.cuda.get_device_properties(0).total_memory
    else:
        device_name = 'cpu'
        total_memory = 0
        logging.debug("No CUDA device detected. Using CPU.")

    device = torch.device(device_name)

    # Helper to clear GPU cache
    def clear_cuda_cache():
        if device_name == 'cuda':
            torch.cuda.empty_cache()

    clear_cuda_cache()

    N = len(pc)

    # Estimate memory usage
    estimated_mem_bytes = (N / 1e6) * (35 * 1024 ** 2)  # 35 MB per 1M points
    estimated_mem_gb = estimated_mem_bytes / (1024 ** 3)

    # Check GPU memory and switch to CPU if insufficient
    if device_name == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        mem_stats = torch.cuda.memory_stats(0)
        allocated = mem_stats["allocated_bytes.all.current"]
        reserved = mem_stats["reserved_bytes.all.current"]
        free_bytes = total_memory - max(allocated, reserved)
        free_gb = free_bytes / (1024 ** 3)

        logging.debug(f"Estimated required memory: {estimated_mem_gb:.3f} GB")
        logging.debug(f"Available GPU memory: {free_gb:.3f} GB")

        if estimated_mem_bytes > free_bytes * 0.8:  # safety margin
            logging.debug("⚠️ Not enough GPU memory. Switching to CPU.")
            device_name = 'cpu'
            device = torch.device('cpu')

    logging.debug(f"Point cloud has {N} points.")

    # Handle small point clouds
    if N < chunk_size:
        return [(np.arange(N), np.ones(N, dtype=bool))]

    # --- 1. Estimate up direction (lowest variance axis) ---
    sample_idx = np.linspace(0, N - 1, min(chunk_size, N), dtype=int)
    sample = torch.tensor(pc[sample_idx, :3], device=device, dtype=torch.float32)
    cov = torch.cov(sample.T)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    up_dir = eigvecs[:, torch.argmin(eigvals)]

    # --- 2. Rotate so up_dir aligns with +Z ---
    z_axis = torch.tensor([0.0, 0.0, 1.0], device=device)
    v = torch.linalg.cross(up_dir, z_axis)
    c = torch.dot(up_dir, z_axis)
    if torch.linalg.norm(v) < 1e-8:
        R_mat = torch.eye(3, device=device)
    else:
        vx = torch.tensor([[0, -v[2], v[1]],
                           [v[2], 0, -v[0]],
                           [-v[1], v[0], 0]], device=device)
        R_mat = torch.eye(3, device=device) + vx + vx @ vx * ((1 - c) / (torch.linalg.norm(v) ** 2))

    pc = torch.tensor(pc[:, :3], device=device, dtype=torch.float32)
    pc = pc @ R_mat.T
    clear_cuda_cache()

    # --- 3. Estimate XY density using central 1/3 x 1/3 cell ---
    pc = pc[:, :2]
    clear_cuda_cache()
    min_xy, _ = pc.min(dim=0)
    max_xy, _ = pc.max(dim=0)
    span = max_xy - min_xy
    third = span / 3
    center_min = min_xy + third
    center_max = max_xy - third
    in_center = ((pc >= center_min) & (pc <= center_max)).all(dim=1)
    center_points = pc[in_center]

    est_density = (center_points.shape[0] / ((center_max - center_min).prod())
                   if center_points.shape[0] >= 100
                   else N / (span[0] * span[1]))

    # --- 4. Determine voxel size ---
    points_per_col = chunk_size / 25
    voxel_area = points_per_col / max(est_density, 1e-8)
    voxel_size = torch.sqrt(voxel_area)

    # --- 5. Compute voxel grid indices ---
    voxel_indices = torch.floor((pc - min_xy) / voxel_size).to(torch.int64)
    ix, iy = voxel_indices[:, 0], voxel_indices[:, 1]
    del voxel_indices, pc
    clear_cuda_cache()

    # Unique voxel keys for grouping
    voxel_ids = (ix.to(torch.int64) << 32) + iy.to(torch.int64)
    unique_voxels, inv = torch.unique(voxel_ids, return_inverse=True)
    del voxel_ids
    clear_cuda_cache()

    # Group indices by voxel
    order = torch.argsort(inv)
    inv_sorted = inv[order]
    change_pos = torch.nonzero(inv_sorted[1:] != inv_sorted[:-1]).flatten() + 1
    splits = torch.cat([torch.tensor([0], device=device), change_pos, torch.tensor([N], device=device)])
    voxel_groups = [order[splits[i]:splits[i+1]].cpu() for i in range(len(splits)-1)]
    del order, inv_sorted, inv
    clear_cuda_cache()

    # Voxel lookup for overlapping neighborhoods
    ix_unique = (unique_voxels >> 32).to(torch.int64)
    iy_unique = (unique_voxels & 0xFFFFFFFF).to(torch.int64)
    voxel_lookup = torch.stack([ix_unique, iy_unique], dim=1)
    del ix_unique, iy_unique, unique_voxels
    clear_cuda_cache()

    # --- 6. Build overlapping 5x5 chunks ---
    offsets = torch.tensor([(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)],
                           device=device, dtype=torch.int64)
    inner_offsets = torch.tensor([(dx, dy) for dx in range(-1, 2) for dy in range(-1, 2)],
                                 device=device, dtype=torch.int64)

    chunks = {}
    vx_min, vy_min = voxel_lookup.min(0).values
    vx_max, vy_max = voxel_lookup.max(0).values
    stride = 3

    # Compute candidate voxel centers along a dimension
    def compute_centers(v_min, v_max):
        v_min, v_max = int(v_min.item()), int(v_max.item())
        n = (v_max - v_min) // stride + 1
        offset = math.ceil(((v_max - v_min) % stride) / 2)
        return [v_min + offset + i*stride for i in range(n)]

    cx_range = compute_centers(vx_min, vx_max)
    cy_range = compute_centers(vy_min, vy_max)

    voxel_hash = {tuple(v.tolist()): i for i, v in enumerate(voxel_lookup.cpu())}

    for cx in cx_range:
        for cy in cy_range:
            outer_neighbors = [(cx + dx, cy + dy) for dx, dy in offsets.tolist()]
            inner_neighbors = {(cx + dx, cy + dy) for dx, dy in inner_offsets.tolist()}

            # Collect outer indices
            outer_indices = [voxel_groups[voxel_hash[nb]].numpy() for nb in outer_neighbors if nb in voxel_hash]
            if not outer_indices:
                continue
            outer_indices = np.concatenate(outer_indices)

            # Collect inner indices
            inner_set = set()
            for nb in inner_neighbors:
                if nb in voxel_hash:
                    inner_set.update(voxel_groups[voxel_hash[nb]].numpy().tolist())
            inner_arr = np.fromiter(inner_set, dtype=np.int64)

            mask = np.isin(outer_indices, inner_arr, assume_unique=False)
            if mask.sum() == 0:
                continue

            chunks[(cx, cy)] = (outer_indices, mask)

    del voxel_hash, offsets, inner_offsets, voxel_lookup
    clear_cuda_cache()

    # --- 7. Merge neighboring small chunks to meet chunk_size ---
    cloud_keys = list(chunks.keys())
    clouds = [chunks[k] for k in cloud_keys]
    keys_to_clouds = {k: i for i, k in enumerate(cloud_keys)}
    groups = [[k] for k in cloud_keys]
    groups.sort(key=lambda g: chunks[g[0]][0].shape[0])
    max_merge_size = chunk_size * 1.2
    merged = []

    def search_neighbors(key, size, excluded_keys):
        # 4-neighborhood: right, up, left, down
        for offset in [(stride, 0), (0, stride), (-stride, 0), (0, -stride)]:
            neighbor_key = (key[0] + offset[0], key[1] + offset[1])
            if neighbor_key in keys_to_clouds:
                neighbor_size = clouds[keys_to_clouds[neighbor_key]][0].shape[0]
                if size + neighbor_size <= max_merge_size and neighbor_key not in excluded_keys:
                    return neighbor_key
        return None

    while groups:
        key_group = groups.pop(0)
        size = clouds[keys_to_clouds[key_group[0]]][0].shape[0]

        if size >= chunk_size:
            merged.append(key_group)
            continue

        merged_flag = False
        for k in key_group:
            neighbor_key = search_neighbors(k, size, key_group)
            if neighbor_key is not None:
                # Merge neighbor
                c_outer_indices, c_mask = clouds[keys_to_clouds[k]]
                n_outer_indices, n_mask = clouds[keys_to_clouds[neighbor_key]]
                all_idx = np.concatenate([c_outer_indices, n_outer_indices])
                all_mask = np.concatenate([c_mask, n_mask])
                combined_outer_indices, inv = np.unique(all_idx, return_inverse=True)
                combined_mask = np.zeros_like(combined_outer_indices, dtype=bool)
                np.logical_or.at(combined_mask, inv, all_mask)

                # Update clouds
                clouds[keys_to_clouds[k]] = (combined_outer_indices, combined_mask)
                clouds[keys_to_clouds[neighbor_key]] = None

                # Redirect neighbor keys to merged group
                for i, ks in enumerate(groups):
                    if neighbor_key in ks:
                        for key in ks:
                            key_group.append(key)
                            keys_to_clouds[key] = keys_to_clouds[k]
                        groups.pop(i)
                        break

                size = clouds[keys_to_clouds[key_group[0]]][0].shape[0]

                # Reinsert in sorted order
                left, right = 0, len(groups)
                while left < right:
                    mid = (left + right) // 2
                    group_size = clouds[keys_to_clouds[groups[mid][0]]][0].shape[0]
                    if group_size < size:
                        left = mid + 1
                    else:
                        right = mid
                groups.insert(left, key_group)
                merged_flag = True
                break

        if not merged_flag:
            merged.append(key_group)

    # Build final chunk list
    final_chunks = []
    for key_group in merged:
        outer_indices, mask = clouds[keys_to_clouds[key_group[0]]]
        final_chunks.append((outer_indices, mask))

    return final_chunks


def boxes_to_corners(boxes: np.ndarray) -> np.ndarray:
    """
    Convert boxes [B, 11] -> corners [B, 8, 3].
    Each box: [qx, qy, qz, qw, cx, cy, cz, sx, sy, sz, class_idx]
    """
    assert boxes.shape[1] == 11, "Input must have shape [B, 11]"
    B = boxes.shape[0]

    quat = boxes[:, :4]           # Quaternion [B,4]
    centers = boxes[:, 4:7]       # Box centers [B,3]
    sizes = boxes[:, 7:10] / 2.0  # Half-sizes

    # Define local box corners
    corners_local = np.array([[1,1,1],[1,1,-1],[1,-1,1],[1,-1,-1],
                              [-1,1,1],[-1,1,-1],[-1,-1,1],[-1,-1,-1]], dtype=np.float32)/2.0
    corners_scaled = corners_local[None, :, :] * (2 * sizes)[:, None, :]

    # Rotate and translate to world frame
    rot_mats = R.from_quat(quat).as_matrix()
    corners_world = np.einsum('bij,bkj->bki', rot_mats, corners_scaled) + centers[:, None, :]
    return corners_world


def chunk_sample(sample, chunk_size, ignore_index):
    """
    Split a point cloud sample dictionary into smaller chunks.

    Args:
        sample (dict): Contains 'xyz', 'label', 'box', etc.
        chunk_size (int): Approximate number of points per chunk.

    Returns:
        List[dict]: Chunked samples.
    """
    points = sample['xyz']
    num_points = points.shape[0]

    # Small samples are returned as-is
    if num_points <= 1.5 * chunk_size:
        return [sample]

    chunks = chunk_pointcloud(points, chunk_size)
    sampled_chunks = []

    for indices, mask in chunks:
        chunk_sample = {}
        for k, v in sample.items():
            if k == 'label':
                # Mask out points outside inner 3x3 area
                if v.shape[0] > 1:
                    cs = v[indices, :].copy()
                    cs[~mask, :] = ignore_index
                    chunk_sample[k] = cs
                else:
                    chunk_sample[k] = v.copy()
            elif k == 'box':
                # Keep boxes fully inside chunk
                pts = sample['xyz'][indices, :]
                max_bounds = pts.max(axis=0)
                min_bounds = pts.min(axis=0)
                box_corners = boxes_to_corners(v)
                inside = (box_corners >= min_bounds) & (box_corners <= max_bounds)
                chunk_sample[k] = v[inside.all(axis=(1,2)), :].copy()
            else:
                chunk_sample[k] = v[indices, :].copy()
        sampled_chunks.append(chunk_sample)

    return sampled_chunks