from pathlib import Path
import numpy as np
import pickle
import argparse
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R

from UniMD3D.preprocessing.generate_instances import compute_instance_labels
from UniMD3D.datasets.individual.nuscenes.metadata import NUSCENES_METADATA

def load_data_list(root_dir, split):
    if split == "train":
        info_path = Path(root_dir) / "info" / "nuscenes_infos_10sweeps_train.pkl"
    elif split == "val":
        info_path = Path(root_dir) / "info" / "nuscenes_infos_10sweeps_val.pkl"
    elif split == "test":
        info_path = Path(root_dir) / "info" / "nuscenes_infos_10sweeps_test.pkl"
    else:
        raise ValueError(f"Invalid split: {split}")

    if not info_path.exists():
        raise FileNotFoundError(f"Info file not found: {info_path}")

    with open(info_path, "rb") as f:
        data_list = pickle.load(f)
    return data_list, info_path

def process_split(root_dir, split):
    print(f"Processing split: {split} in {root_dir}")
    data_list, info_path = load_data_list(root_dir, split)
    
    modified_count = 0
    
    for i, data in tqdm(enumerate(data_list), total=len(data_list)):
        # Load lidar points
        if "lidar_path" not in data:
            continue
            
        lidar_path = Path(root_dir) / "raw" / data["lidar_path"]
        if not lidar_path.exists():
            print(f"Warning: Lidar path does not exist: {lidar_path}")
            continue

        points = np.fromfile(lidar_path, dtype=np.float32, count=-1).reshape([-1, 5])
        xyz = points[:, :3] # (N, 3)

        # Load Labels if available
        labels = None
        if "gt_segment_path" in data:
            gt_segment_path = Path(root_dir) / "raw" / data["gt_segment_path"]
            if gt_segment_path.exists():
                labels = np.fromfile(gt_segment_path, dtype=np.uint8, count=-1).astype(np.int32).reshape(-1, 1)
        
        # Load GT boxes
        if "gt_boxes" in data:
            boxes = data["gt_boxes"].astype(np.float32).reshape(-1, 9)  # x, y, z, l, w, h, theta
            if boxes.shape[0] == 0:
                box = np.zeros((0, 11), dtype=np.float32)
            else:
                gt_names = [gt_name if gt_name != "ignore" else "ignored" for gt_name in data["gt_names"]]
                box_classes = np.array([NUSCENES_METADATA.name_to_class_idx[name] for name in gt_names])
                box_classes = box_classes.astype(np.float32).reshape(-1, 1)
                theta = boxes[:, 6]  # shape (N,)
                quat_xyzw = R.from_euler('z', theta, degrees=False).as_quat().astype(np.float32)
                box = np.hstack([quat_xyzw, boxes[:, :6], box_classes])
            
            # Compute instances
            instance_labels = compute_instance_labels(
                xyz, 
                box, 
                labels=labels, 
                use_ransac=True, 
                assign_background=False
            )
            
            # Generate the box_instance
            box_instances = np.arange(box.shape[0], dtype=np.int32).reshape(-1, 1)

            # If gt_segment_path exists, use it as template
            if "gt_segment_path" in data:
                rel_seg_path = data["gt_segment_path"]
                rel_inst_path = rel_seg_path.replace("_lidarseg.bin", "_lidarinst.bin")
                rel_box_inst_path = rel_seg_path.replace("_lidarseg.bin", "_boxinst.bin")
            else:
                rel_inst_path = data["lidar_path"].replace(".bin", "_lidarinst.bin")
                rel_box_inst_path = data["lidar_path"].replace(".bin", "_boxinst.bin")
            
            abs_inst_path = Path(root_dir) / "raw" / rel_inst_path
            abs_inst_path.parent.mkdir(parents=True, exist_ok=True)
            instance_labels.astype(np.int32).tofile(abs_inst_path)
            abs_box_inst_path = Path(root_dir) / "raw" / rel_box_inst_path
            box_instances.astype(np.int32).tofile(abs_box_inst_path)
            
            data["gt_instance_path"] = rel_inst_path
            data["gt_box_instance_path"] = rel_box_inst_path
            modified_count += 1
        
    # Save updated info
    print(f"Saving updated info to {info_path}")
    with open(info_path, "wb") as f:
        pickle.dump(data_list, f)
    print(f"Done. Generated instances for {modified_count} samples.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Default to standard path relative to this script
    default_root = Path(__file__).resolve().parent.parent.parent / "data" / "nuscenes"
    parser.add_argument("--root_dir", type=str, default=str(default_root))
    args = parser.parse_args()

    for split in ["train", "val", "test"]:
        process_split(args.root_dir, split)
