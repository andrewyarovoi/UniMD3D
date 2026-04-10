#!/usr/bin/env python3
import sys
import json
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

def build_transform_matrix(translation, rotation):
    """Build a 4x4 transform matrix from translation (dict) and quaternion (dict)."""
    t = np.array([translation["x"], translation["y"], translation["z"]], dtype=np.float64)
    quat = np.array([
        rotation["x"], rotation["y"], rotation["z"], rotation["w"]
    ], dtype=np.float64)  # scipy expects [x, y, z, w]
    rot_mat = R.from_quat(quat).as_matrix()
    T = np.eye(4)
    T[:3, :3] = rot_mat
    T[:3, 3] = t
    return T.astype(np.float32)

def transform_points(points, vehicle_to_lidar):
    """
    Transform points from lidar frame to vehicle frame.
    vehicle_to_lidar: 4x4 matrix (vehicle→lidar), so we apply its inverse.
    """
    pts_h = np.hstack([points[:, :3], np.ones((points.shape[0], 1), dtype=points.dtype)])
    transformed = (vehicle_to_lidar @ pts_h.T).T[:, :3]
    return transformed

def process_sequence(raw_seq_dir: Path, processed_seq_dir: Path):
    seq_json = raw_seq_dir / "sequence.json"
    if not seq_json.exists():
        print(f"Skipping {raw_seq_dir}, no sequence.json found.")
        return
    
    with open(seq_json, "r") as f:
        seq_data = json.load(f)

    metadata = seq_data["metadata"]
    frames = seq_data["frames"]

    # Precompute transforms
    vehicle_to_lidar_ext = metadata["vehicle_to_lidar_extrinsics"]
    extrinsics = {
        name: build_transform_matrix(val["translation"], val["rotation"])
        for name, val in vehicle_to_lidar_ext.items()
    }

    # Save the frames as aggregated point clouds
    for frame in tqdm(frames):
        cloud_paths = {
            lidar : raw_seq_dir / val["point_cloud_path"]
            for lidar, val in frame["point_cloud"].items()
        }
        

        clouds = []
        relectives = []
        velocities = []
        labels = []
        subfolder = None
        for lidar, path in cloud_paths.items():
            # Establish subfolder only once
            if subfolder is None:
                subfolder = path.stem.split("_")[-1]

            pc = np.load(path, allow_pickle=True)
            
            # Extract important fields
            cloud = pc['xyz'].astype(np.float32)
            reflectivity = pc['reflectivity'].astype(np.float32)
            velocity = pc['velocity'].astype(np.float32)
            label = pc['semantic_labels_idx'].astype(np.int32)
            transformed = transform_points(cloud, extrinsics[lidar])

            # Append to lists
            clouds.append(transformed)
            relectives.append(reflectivity)
            velocities.append(velocity)
            labels.append(label)
            
        clouds = np.vstack(clouds)
        relectives = np.vstack(relectives)
        velocities = np.vstack(velocities)
        labels = np.vstack(labels)

        assert clouds.shape[0] == relectives.shape[0] == velocities.shape[0] == labels.shape[0], \
            "Mismatch in number of points."
        assert labels.shape[1] == 1, "Labels should have shape (N, 1)."
        assert velocities.shape[1] == 1, "Velocity should have shape (N, 1)."
        assert relectives.shape[1] == 1, "Reflectivity should have shape (N, 1)."
        assert clouds.shape[1] == 3, "XYZ should have shape (N, 3)."

        # Save the clouds
        out_dir = processed_seq_dir / subfolder
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "coord.npy", clouds.astype(np.float32))
        np.save(out_dir / "reflectivity.npy", relectives.astype(np.float32))
        np.save(out_dir / "velocity.npy", velocities.astype(np.float32))
        np.save(out_dir / "labels.npy", labels.astype(np.int32))

        # Save the boxes as json
        boxes = frame["boxes"]
        with open(out_dir / "boxes.json", "w") as f:
            json.dump(boxes, f)

        # Save the boxes as npy [rot_x, rot_y, rot_z, rot_w, x, y, z, size_x, size_y, size_z, class_idx]
        boxes_npy = []
        for box in boxes:
            # Extract pose info
            trans = box["pose"]["translation"]
            rot = box["pose"]["rotation"]
            dims = box["dimensions"]

            # Build row
            row = [
                rot["x"], rot["y"], rot["z"], rot["w"],    # quaternion
                trans["x"], trans["y"], trans["z"],        # position
                dims["x"], dims["y"], dims["z"],           # size
                box["class_idx"],                          # class index
            ]
            boxes_npy.append(row)
        boxes_arr = np.array(boxes_npy, dtype=np.float32)
        assert boxes_arr.shape[1] == 11, "Boxes should have 11 dimensions."
        np.save(out_dir / "boxes.npy", boxes_arr.astype(np.float32))

def main():
    if len(sys.argv) != 3:
        print("Usage: python preprocessing/aevascenes/preprocess_aeva.py <AEVA_RAW_DIR> <AEVA_PROCESSED_DIR>")
        sys.exit(1)

    # Gets the raw_root (source) and the processed_root (output)
    raw_root = Path(sys.argv[1])
    processed_root = Path(sys.argv[2])
    if not raw_root.exists():
        print(f"Error: {raw_root} does not exist.")
        sys.exit(1)
    processed_root.mkdir(parents=True, exist_ok=True)

    # Get the metadata.json object
    seq_json = raw_root / "metadata.json"
    if not seq_json.exists():
        print(f"Error: Cannot find metadata.json in {raw_root}.")
        sys.exit(1)
    with open(seq_json, "r") as f:
        seq_data = json.load(f)

    # Split data to train and test sets
    num_seq = seq_data["num_sequences"]
    split_point = (int)(0.8*num_seq)
    data = seq_data["sequence_uuids"]
    train_split = data[:split_point]
    test_split = data[split_point:]

    # Process training set
    for seq_uuid in train_split:
        input_dir = raw_root / seq_uuid
        if not input_dir.is_dir():
            print(f"Error: Missing directory for uuid {seq_uuid} ({input_dir}). Aborted.")
            sys.exit(1)
        
        print(f"\nProcessing {input_dir}")
        out_dir = processed_root / "train" / seq_uuid
        process_sequence(input_dir, out_dir)

    # Process test set
    for seq_uuid in test_split:
        input_dir = raw_root / seq_uuid
        if not input_dir.is_dir():
            print(f"Error: Missing directory for uuid {seq_uuid} ({input_dir}). Aborted.")
            sys.exit(1)
        
        print(f"\nProcessing {input_dir}")
        out_dir = processed_root / "test" / seq_uuid
        process_sequence(input_dir, out_dir)

if __name__ == "__main__":
    main()
