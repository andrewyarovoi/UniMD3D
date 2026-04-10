from UniMD3D.datasets.core.base_dataset import BasePointCloudDataset
from UniMD3D.datasets.individual.nuscenes.metadata import NUSCENES_METADATA
from scipy.spatial.transform import Rotation as R
from pathlib import Path
import numpy as np
import pickle

class nuScenesDataset(BasePointCloudDataset):
    """Dataset class for nuScenes dataset."""

    def __init__(self, root_dir: str, split: str = "train", metadata=NUSCENES_METADATA, augmentations=None):
        super().__init__(root_dir, metadata, augmentations=augmentations)
        self.split = split

        self._get_data_list()

    def _get_info_path(self, split):
        if split == "train":
            return Path(self.root_dir) / "info" / f"nuscenes_infos_10sweeps_train.pkl"
        elif split == "val":
            return Path(self.root_dir) / "info" / f"nuscenes_infos_10sweeps_val.pkl"
        elif split == "test":
            return Path(self.root_dir) / "info" / f"nuscenes_infos_10sweeps_test.pkl"
        else:
            raise NotImplementedError

    def _get_data_list(self) -> None:
        """Generate a list of file paths for the specified split."""
        
        if isinstance(self.split, str):
            info_paths = [self._get_info_path(self.split)]
        elif isinstance(self.split, list):
            info_paths = [self._get_info_path(s) for s in self.split]
        else:
            raise NotImplementedError
        
        self.data_list = []
        for info_path in info_paths:
            with open(info_path, "rb") as f:
                info = pickle.load(f)
                self.data_list.extend(info)

        self.data_list.sort(key=lambda x: x["token"])

        assert(len(self.data_list) > 0), "No data found for the specified split."
        return 
    
    def __len__(self):
        """Length of the dataset."""
        return len(self.data_list)

    def _load_sample(self, idx: int) -> dict:
        """Load a single sample from disk."""
        data = self.data_list[idx]

        # Load data based on json file
        lidar_path = Path(self.root_dir) / "raw" / data["lidar_path"]
        points = np.fromfile(lidar_path, dtype=np.float32, count=-1).reshape([-1, 5])
        xyz = points[:, :3]
        intensity = points[:, 3].reshape([-1, 1])

        sample = {
            "xyz": xyz,
            "intensity": intensity
        }

        if "gt_segment_path" in data.keys():
            gt_segment_path = Path(self.root_dir) / "raw" / data["gt_segment_path"]
            label = np.fromfile(gt_segment_path, dtype=np.uint8, count=-1).astype(np.int32).reshape(-1, 1)
            sample["label"] = label
        
        if "gt_boxes" in data.keys():
            boxes = data["gt_boxes"].astype(np.float32).reshape(-1, 9)  # x, y, z, l, w, h, theta
            if boxes.shape[0] == 0:
                sample["box"] = np.zeros((0, 11), dtype=np.float32)
            else:    
                gt_names = [gt_name if gt_name != "ignore" else "ignored" for gt_name in data["gt_names"]]
                box_classes = np.array([self.metadata.labels.name_to_input_idx[name] for name in gt_names])
                box_classes = box_classes.astype(np.float32).reshape(-1, 1)
                theta = boxes[:, 6]  # shape (N,)
                quat_xyzw = R.from_euler('z', theta, degrees=False).as_quat().astype(np.float32)
                box = np.hstack([quat_xyzw, boxes[:, :6], box_classes])
                sample["box"] = box
        
        if "gt_instance_path" in data.keys():
            gt_instance_path = Path(self.root_dir) / "raw" / data["gt_instance_path"]
            instance = np.fromfile(gt_instance_path, dtype=np.int32, count=-1).reshape(-1, 1)
            sample["instance"] = instance

        if "gt_box_instance_path" in data.keys():
            gt_box_instance_path = Path(self.root_dir) / "raw" / data["gt_box_instance_path"]
            box_instance = np.fromfile(gt_box_instance_path, dtype=np.int32, count=-1).reshape(-1, 1)
            sample["box_instance"] = box_instance

        return sample
    
if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    metadata = NUSCENES_METADATA
    path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "nuscenes"

    print("Loading dataset from: ", path.absolute())
    dataset = nuScenesDataset(root_dir=path, metadata=metadata,split="train")
    sample = dataset[0]

    print(f"Dataset length: {len(dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", metadata.labels.names)

    if "label" in sample:
        labels = sample["dataset_metadata"].labels.to_internal_idx(sample["label"])
    else:
        labels = None
    PointCloudViewer(
        sample["xyz"],
        intensity=sample["intensity"], 
        box=sample.get("box", None),
        label=labels,
        instance=sample.get("instance", None),
        label_names=metadata.labels.names)