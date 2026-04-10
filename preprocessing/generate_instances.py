import numpy as np
from scipy.spatial.transform import Rotation as R
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import os
from typing import List

def compute_instance_labels(xyz, boxes, labels=None, use_ransac=True, assign_background=False):
    """
    Computes instance labels for a point cloud given bounding boxes.

    Args:
        xyz: (N, 3) numpy array of point coordinates.
        boxes: (B, 11) numpy array. Each row:
               [rot_x, rot_y, rot_z, rot_w, cx, cy, cz, sx, sy, sz, class_idx]
        labels: (N, 1) optional numpy array of semantic labels.
        use_ransac: bool, whether to remove ground plane points via RANSAC
                    (only applies if labels is None).
        assign_background: bool, whether to assign instance labels to background
                    points based on semantic labels.

    Returns:
        instance_labels: (N, 1) numpy array.
                         - Values [0, B-1] indicate the box index.
                         - Values >= B indicate background points (offset by class ID) 
                           if labels are provided.
                         - Value -1 indicates unassigned background (if no labels provided).
    """
    N = xyz.shape[0]
    B = boxes.shape[0]

    # Initialize outputs: -1 for background/unassigned
    instance_labels = np.full((N, 1), -1, dtype=np.int32)
    
    # Track minimum normalized distance to handle overlapping boxes
    min_norm_dists = np.full((N,), np.inf, dtype=np.float32)

    # Pre-compute box radii for fast pre-filtering (bounding sphere check)
    box_radii = np.linalg.norm(boxes[:, 7:10] / 2.0, axis=1)

    # --- PART 1: Assign Points to Boxes ---
    for i in range(B):
        box = boxes[i]
        quat = box[0:4]   # rot_x, rot_y, rot_z, rot_w
        center = box[4:7] # cx, cy, cz
        size = box[7:10]  # sx, sy, sz
        class_idx = int(box[10])

        # 1. Efficient Pre-filtering (Bounding Sphere)
        diff_global = xyz - center
        dist_sq_global = np.sum(diff_global**2, axis=1)
        
        # Check against squared radius (add 5% buffer for safety)
        potential_mask = dist_sq_global <= (box_radii[i] * 1.05)**2
        
        if not np.any(potential_mask):
            continue

        # Indices of points to process
        idxs = np.where(potential_mask)[0]
        pts_subset = xyz[idxs]

        # 2. Transform to Local Box Frame
        pts_centered = pts_subset - center
        rot = R.from_quat(quat)
        # Apply inverse rotation to transform World -> Box Local
        pts_local = rot.apply(pts_centered, inverse=True)

        # 3. Check Inside Bounds
        half_size = size / 2.0
        valid_subset_mask = np.all(np.abs(pts_local) <= half_size, axis=1)

        if not np.any(valid_subset_mask):
            continue
        
        # 4. Logic Branching
        if labels is not None:
            # LABEL PROVIDED: Filter by class
            current_labels = labels[idxs].flatten()
            class_match_mask = (current_labels == class_idx)
            final_mask_subset = valid_subset_mask & class_match_mask

        else:
            # NO LABELS: Optional RANSAC
            final_mask_subset = valid_subset_mask

            if use_ransac:
                pts_in_box = pts_local[final_mask_subset]
                
                # Heuristic: need enough points to form a plane
                if pts_in_box.shape[0] > 10:
                    sx, sy, sz = size
                    z_bottom = -sz / 2.0
                    z_margin = (0.25 * sz) / 2.0 
                    
                    # Search region centered at bottom of box
                    ground_candidates_mask = (
                        (np.abs(pts_local[:, 0]) <= (1.5 * sx / 2)) &
                        (np.abs(pts_local[:, 1]) <= (1.5 * sy / 2)) &
                        (pts_local[:, 2] >= (z_bottom - z_margin)) &
                        (pts_local[:, 2] <= (z_bottom + z_margin))
                    )
                    
                    ground_pts = pts_local[ground_candidates_mask]

                    if ground_pts.shape[0] >= 3:
                        plane_eq = _fit_plane_ransac(ground_pts, thresh=0.02)
                        
                        if plane_eq is not None:
                            a, b, c, d = plane_eq

                            # Check that normal faces up (indication that the floor plane is found)
                            if np.abs(c) >= np.cos(np.deg2rad(5.0)):
                                dists_to_plane = np.abs(pts_in_box @ np.array([a,b,c]) + d)
                                is_ground = dists_to_plane <= 0.02
                                subset_indices = np.where(final_mask_subset)[0]
                                final_mask_subset[subset_indices[is_ground]] = False

        # 5. Assignment with Conflict Resolution
        if np.any(final_mask_subset):
            update_idxs = idxs[final_mask_subset]
            
            # Normalized distance: || [x/sx, y/sy, z/sz] ||
            pts_to_assign = pts_local[final_mask_subset]
            norm_vecs = pts_to_assign / size 
            dists = np.linalg.norm(norm_vecs, axis=1)

            # Check against existing min distances (closest box wins)
            current_mins = min_norm_dists[update_idxs]
            better_mask = dists < current_mins
            
            final_update_idxs = update_idxs[better_mask]
            
            # Assign Box Index
            instance_labels[final_update_idxs] = i 
            min_norm_dists[final_update_idxs] = dists[better_mask]

    # --- PART 2: Handle Background Points ---
    if assign_background and labels is not None:
        # Identify points not assigned to any box
        unassigned_mask = (instance_labels == -1)
        
        if np.any(unassigned_mask):
            # Extract semantic labels for these points
            bg_classes = labels[unassigned_mask].flatten().astype(np.int32)
            
            # Create unique ID: Box_Count + Semantic_Class_ID
            # This avoids collision with box IDs [0 ... B-1]
            instance_labels[unassigned_mask] = B + bg_classes

    return instance_labels

def _fit_plane_ransac(points, thresh=0.02, iter=50):
    """Minimal vectorized RANSAC for plane fitting."""
    n_points = points.shape[0]
    best_inliers = -1
    best_plane = None
    
    pts_h = np.hstack([points, np.ones((n_points, 1))])
    
    for _ in range(iter):
        idx = np.random.choice(n_points, 3, replace=False)
        p1, p2, p3 = points[idx]
        
        v1 = p2 - p1
        v2 = p3 - p1
        normal = np.cross(v1, v2)
        norm_mag = np.linalg.norm(normal)
        
        if norm_mag < 1e-6: continue
        
        normal = normal / norm_mag
        d = -np.dot(normal, p1)
        plane = np.array([normal[0], normal[1], normal[2], d])
        
        dists = np.abs(pts_h @ plane)
        inliers = np.sum(dists < thresh)
        
        if inliers > best_inliers:
            best_inliers = inliers
            best_plane = plane
            if best_inliers > 0.9 * n_points:
                break
                
    return best_plane

def process_path(
    path: str,
    xyz_filename: str,
    box_filename: str = "boxes.npy",
    instance_filename: str = "instance.npy",
    semantic_filename: str = None,
    replace_if_exists: bool = False,
    use_ransac: bool = True,
    assign_background=False
) -> None:
    """Load arrays from `path`, generate instance labels, and save to instance filename.
    """
    output_file = os.path.join(path, instance_filename)
    if not replace_if_exists and os.path.exists(output_file):
        return

    xyz = np.load(os.path.join(path, xyz_filename))
    boxes = np.load(os.path.join(path, box_filename))

    if semantic_filename is not None:
        semantic = np.load(os.path.join(path, semantic_filename))
    else:
        semantic = None
    instances = compute_instance_labels(xyz, boxes, semantic, use_ransac, assign_background)
    np.save(output_file, instances)

    if boxes.shape[0] > 0:
        box_instances = np.arange(boxes.shape[0], dtype=np.int32).reshape(-1, 1)
    else:
        box_instances = np.empty((0, 1), dtype=np.int32)
    np.save(os.path.join(path, "box_instance.npy"), box_instances)

def process_all_files(
    root: str,
    xyz_filename: str,
    box_filename: str = "boxes.npy",
    instance_filename: str = "instance.npy",
    semantic_filename: str = None,
    replace_if_exists: bool = False,
    use_ransac: bool = True,
    assign_background: bool = False,
    max_workers: int = 8
) -> None:
    """Walk ``root`` to find folders with the required input files and process them in parallel.

    Args:
        root (str): Directory to search for dataset folders.
        xyz_filename (str): Filename for point clouds to look for (e.g., ``"xyz.npy"``).
        box_filename (str): Filename for bounding boxes to look for (default: ``"boxes.npy"``).
        instance_filename (str): Output filename to write instance labels to (default: ``"instances.npy"``).
        semantic_filename (str or None): Optional semantic labels filename. If provided, only
            folders containing this file will be processed; if ``None``, semantic labels are
            considered optional.
        replace_if_exists (bool): If ``True``, overwrite existing instance files in the
            target folder; otherwise skip folders that already contain ``instance_filename``.
        use_ransac (bool): Whether to enable RANSAC-based ground removal when computing
            instance labels (applies when semantic labels are not provided).
        assign_background: bool, whether to assign instance labels to background
            points based on semantic labels.
        max_workers (int): Number of worker threads to use for parallel processing.

    Returns:
        None
    """
    paths: List[str] = []
    for dirpath, _, filenames in os.walk(root):
        # Require the point cloud and box files; semantic file is optional unless specified
        has_xyz = xyz_filename in filenames
        has_boxes = box_filename in filenames
        has_semantic = (semantic_filename is None) or (semantic_filename in filenames)
        if has_xyz and has_boxes and has_semantic:
            paths.append(dirpath)

    if not paths:
        return

    # Uncomment to disable multithreading for easier debugging
    # for p in tqdm(paths):
    #     process_path(
    #         p,
    #         xyz_filename,
    #         box_filename,
    #         instance_filename,
    #         semantic_filename,
    #         replace_if_exists,
    #         use_ransac,
    #         assign_background
    #     )
    # return

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                process_path,
                p,
                xyz_filename,
                box_filename,
                instance_filename,
                semantic_filename,
                replace_if_exists,
                use_ransac,
                assign_background
            )
            for p in paths
        ]
        print(f"Processing {len(paths)} folders in {root}")
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Progress"):
            # iterate to surface exceptions from worker threads
            _ = fut.result()
