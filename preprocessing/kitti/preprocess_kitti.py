from __future__ import annotations
import argparse
from pathlib import Path
from typing import Tuple, List
import numpy as np
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R

# class name to label id mapping
CLASS_TO_LABEL = {
    'Car': 0,
    'Pedestrian': 1,
    'Cyclist': 2,
    'Van': 3,
    'Truck': 4,
    'Person_sitting': 5,
    'Tram': 6,
    'Misc': 7,
    'DontCare': -1
}

# base box corners in camera coords (shape 8x3)
_BASE_BOX_CORNERS = np.array([
    [0.5, 0.0, 0.5],
    [0.5, 0.0, -0.5],
    [-0.5, 0.0, -0.5],
    [-0.5, 0.0, 0.5],
    [0.5, -1.0, 0.5],
    [0.5, -1.0, -0.5],
    [-0.5, -1.0, -0.5],
    [-0.5, -1.0, 0.5]
], dtype=np.float32)  # will scale by (length, height, width)

def oriented_box_from_corners(corners: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # estimate oriented box from its 8 corners
    corners = np.asarray(corners, dtype=np.float64)
    if corners.shape != (8, 3):
        raise ValueError("corners must be (8,3)")
    center = corners.mean(axis=0)
    pts = corners - center
    # svd for principal axes
    U, _, _ = np.linalg.svd(pts.T @ pts, full_matrices=False)
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1
    proj = (U.T @ pts.T).T
    mins = proj.min(axis=0)
    maxs = proj.max(axis=0)
    sizes = maxs - mins
    return center.astype(np.float32), U.astype(np.float32), sizes.astype(np.float32)

def read_calibration_file(filename: Path) -> Tuple[np.ndarray, np.ndarray]:
    # read calibration file extracting R0_rect and Tr_velo_to_cam
    data = {}
    with filename.open('r') as f:
        for line in f:
            if ':' not in line:
                continue
            key, value = line.split(':', 1)
            vals = value.strip().split()
            if not vals:
                continue
            data[key.strip()] = np.fromiter((float(x) for x in vals), dtype=np.float64)
    if 'R0_rect' not in data or 'Tr_velo_to_cam' not in data:
        raise ValueError(f"missing calibration keys in {filename}")
    R0_rect = data['R0_rect'].reshape(3, 3).astype(np.float32)
    Tr_velo_to_cam = data['Tr_velo_to_cam'].reshape(3, 4).astype(np.float32)
    return R0_rect, Tr_velo_to_cam

def parse_label_line(line: str) -> Tuple[str, float, int, float, List[float], List[float]]:
    # parse one KITTI label line
    parts = line.strip().split()
    if len(parts) < 15:
        raise ValueError("malformed label line")
    obj_type = parts[0]
    trunc = float(parts[1])
    occ = int(parts[2])
    alpha = float(parts[3])
    bbox = list(map(float, parts[4:8]))
    dims = list(map(float, parts[8:11]))  # height, width, length
    loc = list(map(float, parts[11:14]))  # x,y,z in camera coords
    ry = float(parts[14])
    return obj_type, trunc, occ, alpha, bbox, dims + loc + [ry]

def build_box_corners(length: float, height: float, width: float) -> np.ndarray:
    # scale base corners (8,3)
    scale = np.array([length, height, width], dtype=np.float32)
    return _BASE_BOX_CORNERS * scale

def process_sample(split_name: str, sample_id: str, root_path: Path, output_path: Path) -> None:
    # process one sample id
    out_dir = output_path / split_name / sample_id
    out_dir.mkdir(parents=True, exist_ok=True)

    is_test = split_name == "test"
    pc_folder = root_path / ("testing" if is_test else "training") / "velodyne"
    pc_path = pc_folder / f"{sample_id}.bin"

    cloud = np.fromfile(pc_path, dtype=np.float32).reshape(-1, 4)
    xyz = cloud[:, :3]
    intensity = cloud[:, 3:4]
    np.save(out_dir / "coord.npy", xyz)
    np.save(out_dir / "intensity.npy", intensity)

    if is_test:
        return

    label_path = root_path / "training" / "label_2" / f"{sample_id}.txt"
    if not label_path.exists():
        return

    calib_path = root_path / "training" / "calib" / f"{sample_id}.txt"
    R0_rect, Tr_velo_to_cam = read_calibration_file(calib_path)

    # homogeneous transforms
    R0_homo = np.eye(4, dtype=np.float32)
    R0_homo[:3, :3] = R0_rect
    R0_inv = np.linalg.inv(R0_homo)
    Tr_velo_to_cam_h = np.vstack((Tr_velo_to_cam, np.array([0, 0, 0, 1], dtype=np.float32)))
    Tr_cam_to_velo = np.linalg.inv(Tr_velo_to_cam_h)

    labels = []
    add_data = []

    with label_path.open("r", encoding="utf-8") as lf:
        for line in lf:
            if not line.strip():
                continue
            try:
                obj_type, trunc, occ, alpha, bbox, nums = parse_label_line(line)
            except ValueError:
                continue
            class_idx = CLASS_TO_LABEL.get(obj_type, -1)
            if class_idx < 0:
                continue
            height, width, length, x, y, z, rot_y = nums
            # build box corners in camera coords
            corners_cam = build_box_corners(length, height, width)
            # rotate around y
            rot_mat_y = R.from_euler('y', rot_y, degrees=False).as_matrix().astype(np.float32)
            corners_cam = (rot_mat_y @ corners_cam.T).T + np.array([x, y, z], dtype=np.float32)
            # to lidar
            corners_h = np.concatenate((corners_cam, np.ones((8, 1), dtype=np.float32)), axis=1)
            corners_lidar = (Tr_cam_to_velo @ R0_inv @ corners_h.T)[:3].T
            center, R_box, sizes = oriented_box_from_corners(corners_lidar)
            quat = R.from_matrix(R_box).as_quat().astype(np.float32)
            labels.append(np.concatenate((quat, center, sizes, [class_idx])).astype(np.float32))
            add_data.append([trunc, occ, alpha, *bbox])

    if labels:
        np.save(out_dir / "boxes.npy", np.vstack(labels))
        np.save(out_dir / "boxes_additional.npy", np.asarray(add_data, dtype=np.float32))
    else:
        np.save(out_dir / "boxes.npy", np.zeros((0, 11), dtype=np.float32))
        np.save(out_dir / "boxes_additional.npy", np.zeros((0, 7), dtype=np.float32))

def verify_structure(root: Path) -> None:
    # verify required kitti folders
    required = [
        root / "testing" / "velodyne",
        root / "testing" / "calib",
        root / "training" / "velodyne",
        root / "training" / "calib",
        root / "training" / "label_2"
    ]
    for p in required:
        if not p.exists():
            raise FileNotFoundError(f"missing required path: {p}")

def load_split_ids(splits_dir: Path, filename: str) -> List[str]:
    # load ids from one split file
    path = splits_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"split file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def main() -> None:
    parser = argparse.ArgumentParser(description="process kitti dataset into per-sample npy assets")
    parser.add_argument("--source", type=str, default="data/raw/kitti", help="path to kitti root")
    parser.add_argument("--dest", type=str, default="data/kitti", help="path to output root")
    args = parser.parse_args()

    source_path = Path(args.source)
    dest_path = Path(args.dest)
    dest_path.mkdir(parents=True, exist_ok=True)

    verify_structure(source_path)

    splits_dir = Path(__file__).parent / "splits"
    split_files = ["train.txt", "val.txt", "test.txt"]

    for split_file in split_files:
        ids = load_split_ids(splits_dir, split_file)
        split_name = split_file[:-4]
        print(f"processing split: {split_name} ({len(ids)} samples)")
        for sample_id in tqdm(ids, desc=split_name):
            process_sample(split_name, sample_id, source_path, dest_path)

if __name__ == "__main__":
    main()
