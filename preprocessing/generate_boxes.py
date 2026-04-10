import numpy as np
from scipy.spatial.transform import Rotation as R
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import os
from typing import List, Optional


def generate_bounding_boxes(
    xyz: np.ndarray,
    instances: np.ndarray,
    semantic: np.ndarray,
    ignore_labels: Optional[List[int]] = None,
    align_yaw: bool = True,
    orient_floor_upright: bool = False,
    floor_index: int = None,
) -> np.ndarray:
    """
    Generate yaw-oriented bounding boxes (one per instance) from a point cloud.

    Args:
        xyz: (N, 3) float array of points (x, y, z).
        instances: (N,) int array of instance ids (background/unlabeled may be negative).
        semantic: (N,) int array of semantic labels.
        ignore_labels: list of semantic labels to skip.
        align_yaw: if True, compute a rotated (yaw-aligned) box in the XY plane using 2D PCA
            plus a small grid search to minimize box area. If False, use axis-aligned XY boxes.
        orient_floor_upright: if True, rotate the whole point cloud so the dominant floor
            plane normal is aligned with +Z before computing boxes, then rotate centers/rotations
            back to the original coordinate frame before returning.
        floor_index: required when orient_floor_upright is True; the semantic label index used
            to identify floor points for estimating the floor plane.

    Returns:
        boxes: (M, 11) float32 array. Each row is:
            [qx, qy, qz, qw, cx, cy, cz, sx, sy, sz, semantic_label]
        - Quaternion order follows scipy Rotation.as_quat() -> (x, y, z, w).
        - cx,cy,cz are the box center in the original input coordinate frame.
        - sx,sy are box extents along the local X and Y (horizontal) axes, sz is vertical extent.
        box_instances: (M, 1) int32 array of ids of source instances for each box.
    """

    if ignore_labels is None:
        ignore_labels = []

    if instances.ndim == 2 and instances.shape[1] != 1:
        instances = instances[:, 0]
    if semantic.ndim == 2 and semantic.shape[1] != 1:
        semantic = semantic[:, 0]
    instances = instances.astype(np.int32).flatten()
    semantic = semantic.astype(np.int32).flatten()
    unique_instances = np.unique(instances)

    boxes: List[List[float]] = []
    box_instances: List[int] = []

    if orient_floor_upright:
        if floor_index is None:
            raise ValueError("floor_index must be provided when orient_floor_upright is True.")
        floor_mask = (semantic == floor_index)
        if np.sum(floor_mask.astype(np.int32)) > 3:
            floor_points = xyz[floor_mask]

            cov = np.cov(floor_points.T)
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            # The normal to the floor plane is the eigenvector with the smallest eigenvalue
            normal_vector = eigenvectors[:, np.argmin(eigenvalues)]
            # Compute rotation to align normal_vector with Z axis (using Rodriques' rotation formula)
            z_axis = np.array([0.0, 0.0, 1.0])
            v = np.cross(normal_vector, z_axis)
            c = np.dot(normal_vector, z_axis)
            s = np.linalg.norm(v)
            if s < 1e-6:
                R_floor = np.eye(3)
            else:
                v_skew = np.array([[0, -v[2], v[1]],
                                [v[2], 0, -v[0]],
                                [-v[1], v[0], 0]])
                R_floor = np.eye(3) + v_skew + v_skew @ v_skew * ((1 - c) / (s ** 2))
            # Rotate all points to align floor upright
            xyz = (R_floor @ xyz.T).T
        else:
            R_floor = np.eye(3)

    for inst_id in unique_instances:
        # skip background / unlabeled instances (negative ids)
        if inst_id < 0:
            continue

        mask = (instances == inst_id) & (semantic >= 0)
        if np.sum(mask.astype(np.int32)) <= 3:
            continue

        # pick the most common semantic label for this instance
        semantic_label = int(np.bincount(semantic[mask]).argmax())
        if semantic_label in ignore_labels:
            continue

        # use x,y to estimate horizontal orientation (2D PCA)
        points_xy = xyz[mask, :2]

        # z extents are axis-aligned (always)
        z_vals = xyz[mask, 2]
        zmin, zmax = float(np.min(z_vals)), float(np.max(z_vals))
        sz = float(zmax - zmin)

        if align_yaw:
            # use PCA to find initial orientation
            mean_xy = np.mean(points_xy, axis=0)
            centered = points_xy - mean_xy

            # covariance and eigen-decomposition (2x2)
            cov = np.cov(centered.T)
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            # sort eigenvectors by eigenvalue descending to form rotation matrix
            idx = np.argsort(eigenvalues)[::-1]
            rot2d = eigenvectors[:, idx]

            if np.linalg.det(rot2d) < 0:
                rot2d[:, 0] *= -1

            # project into rotated frame and compute extents
            aligned = centered @ rot2d
            mins = np.min(aligned, axis=0)
            maxs = np.max(aligned, axis=0)

            # use grid search to find optimal yaw angle minimizing box area
            search_angles = (
                (9, 90.0),
                (12, 12.0),
                (10, 1.0)
            )

            best_angle = 0.0
            best_area = (maxs[0] - mins[0]) * (maxs[1] - mins[1])
            for n_angles, angle_range in search_angles:
                angles = np.linspace(
                    best_angle - angle_range / 2.0,
                    best_angle + angle_range / 2.0,
                    n_angles,
                    endpoint=True
                )
            
                for angle in angles:
                    theta = np.deg2rad(angle)
                    c, s = np.cos(theta), np.sin(theta)
                    rot = np.array([[c, -s], [s, c]], dtype=float)
                    rotated_pts = aligned @ rot
                    r_mins = np.min(rotated_pts, axis=0)
                    r_maxs = np.max(rotated_pts, axis=0)
                    area = (r_maxs[0] - r_mins[0]) * (r_maxs[1] - r_mins[1])
                    if area < best_area:
                        best_area = area
                        best_angle = angle
            
            # recompute final rotation
            theta = np.deg2rad(best_angle)
            c, s = np.cos(theta), np.sin(theta)
            rot_correction = np.array([[c, -s], [s, c]], dtype=float)

            aligned = aligned @ rot_correction
            rot2d = rot2d @ rot_correction
            mins = np.min(aligned, axis=0)
            maxs = np.max(aligned, axis=0)
            sx = float(maxs[0] - mins[0])
            sy = float(maxs[1] - mins[1])

            # center in world coordinates: mean + rotated midpoint
            midpoint_local = np.array([(mins[0] + maxs[0]) / 2.0, (mins[1] + maxs[1]) / 2.0])
            center_xy = mean_xy + rot2d @ midpoint_local
            center = np.array([float(center_xy[0]), float(center_xy[1]), float((zmin + zmax) / 2.0)])

            # build 3x3 rotation for quaternion conversion
            rot3d = np.eye(3, dtype=float)
            rot3d[:2, :2] = rot2d
            if orient_floor_upright:
                center = (R_floor.T @ center.reshape(3, 1)).flatten()
                rot3d = R_floor.T @ rot3d
            if np.linalg.det(rot3d) < 0:  # reflection detected
                rot3d[:, 0] *= -1
            quat = R.from_matrix(rot3d).as_quat()  # (x, y, z, w)
        else:
            # axis-aligned box in XY plane
            mins = np.min(points_xy, axis=0)
            maxs = np.max(points_xy, axis=0)
            sx = float(maxs[0] - mins[0])
            sy = float(maxs[1] - mins[1])
            rot2d = np.eye(2, dtype=float)
            center = np.array([float((maxs[0] + mins[0]) / 2.0), float((maxs[1] + mins[1]) / 2.0), float((zmin + zmax) / 2.0)])
            quat = np.array([0.0, 0.0, 0.0, 1.0])

        box = [*quat, *center, sx, sy, sz, float(semantic_label)]
        boxes.append(box)
        box_instances.append(inst_id)

    if len(boxes) == 0:
        return np.empty((0, 11), dtype=np.float32), np.empty((0, 1), dtype=np.int32)

    return np.asarray(boxes, dtype=np.float32), np.asarray(box_instances, dtype=np.int32).reshape(-1, 1)

def process_path(
    path: str,
    xyz_filename: str,
    instance_filename: str,
    semantic_filename: str,
    ignore_labels: Optional[List[int]] = None,
    replace_if_exists: bool = False,
    align_yaw: bool = True,
    orient_floor_upright: bool = False,
    floor_index: int = None,
) -> None:
    """Load arrays from `path`, generate bounding boxes, and save to `boxes.npy`.

    If `boxes.npy` already exists the function returns immediately.
    """
    if ignore_labels is None:
        ignore_labels = []

    output_file = os.path.join(path, "boxes.npy")
    if not replace_if_exists and os.path.exists(output_file):
        return

    xyz = np.load(os.path.join(path, xyz_filename))
    instances = np.load(os.path.join(path, instance_filename))
    semantic = np.load(os.path.join(path, semantic_filename))
    boxes, box_instances = generate_bounding_boxes(
        xyz, instances, semantic, ignore_labels, align_yaw, orient_floor_upright, floor_index)
    np.save(output_file, boxes)
    np.save(os.path.join(path, "box_instance.npy"), box_instances)

def process_all_files(
    root: str,
    xyz_filename: str,
    instance_filename: str,
    semantic_filename: str,
    ignore_labels: Optional[List[int]] = None,
    max_workers: int = 8,
    replace_if_exists: bool = False,
    align_yaw: bool = True,
    orient_floor_upright: bool = False,
    floor_index: int = None,
) -> None:
    """Walk `root` to find folders with required .npy files and process them in parallel.

    Args:
        root: directory to search.
        xyz_filename, instance_filename, semantic_filename: filenames to look for in each folder.
        ignore_labels: semantic labels to skip when creating boxes.
        max_workers: number of threads for parallel processing.
        replace_if_exists: if True, overwrite existing `boxes.npy` files.
        align_yaw: if True, compute a rotated (yaw-aligned) box in the XY plane using 2D PCA
            plus a small grid search to minimize box area. If False, use axis-aligned XY boxes.
        orient_floor_upright: if True, rotate the whole point cloud so the dominant floor
            plane normal is aligned with +Z before computing boxes, then rotate centers/rotations
            back to the original coordinate frame before returning.
        floor_index: required when orient_floor_upright is True; the semantic label index used
            to identify floor points for estimating the floor plane.
    """
    if ignore_labels is None:
        ignore_labels = []

    paths: List[str] = []
    for dirpath, _, filenames in os.walk(root):
        if all(f in filenames for f in (xyz_filename, instance_filename, semantic_filename)):
            paths.append(dirpath)

    if not paths:
        return

    # Uncomment to disable multithreading for easier debugging
    # for p in tqdm(paths):
    #     process_path(
    #         p,
    #         xyz_filename,
    #         instance_filename,
    #         semantic_filename,
    #         ignore_labels,
    #         replace_if_exists,
    #         align_yaw,
    #         orient_floor_upright,
    #         floor_index
    #     )
    # return

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                process_path, 
                p, 
                xyz_filename, 
                instance_filename, 
                semantic_filename, 
                ignore_labels, 
                replace_if_exists,
                align_yaw,
                orient_floor_upright,
                floor_index
            )
            for p in paths
        ]
        print(f"Processing {len(paths)} folders in {root}")
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Progress"):
            # iterate to surface exceptions from worker threads
            _ = fut.result()
