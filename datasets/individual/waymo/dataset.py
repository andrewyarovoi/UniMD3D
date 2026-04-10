from UniMD3D.datasets.core.base_dataset import BasePointCloudDataset
from UniMD3D.datasets.individual.waymo.metadata import WAYMO_METADATA
from UniMD3D.datasets.core.metadata import TaskType
from pathlib import Path
import numpy as np

class WaymoDataset(BasePointCloudDataset):
    """Dataset class for Waymo Open Dataset."""

    def __init__(self, root_dir: str, split: str = "train", metadata=WAYMO_METADATA, augmentations=None):
        super().__init__(root_dir, metadata, augmentations=augmentations)
        self.split = split

        self._get_data_list()

    def _get_data_list(self) -> None:
        """Generate a list of file paths for the specified split."""

        split_to_dir = {
            "train": "training",
            "val": "validation",
            "test": "testing"
        }
        
        if isinstance(self.split, str):
            if self.split in split_to_dir:
                split_path = Path(self.root_dir) / split_to_dir[self.split]
                self.data_list = [subsubdir
                                  for subdir in split_path.iterdir() if subdir.is_dir()
                                  for subsubdir in subdir.iterdir() if subsubdir.is_dir()]
            else:
                raise NotImplementedError("Waymo dataset only supports 'train', 'val', and 'test' splits for segmentation.")
        elif isinstance(self.split, list):
            self.data_list = []
            for split in self.split:
                if split in split_to_dir:
                    split_path = Path(self.root_dir) / split_to_dir[split]
                    self.data_list += [subsubdir
                                       for subdir in split_path.iterdir() if subdir.is_dir()
                                       for subsubdir in subdir.iterdir() if subsubdir.is_dir()]
                else:
                    raise NotImplementedError("Waymo dataset only supports 'train', 'val', and 'test' splits for segmentation.")
        else:
            raise NotImplementedError
        
        self.data_list = sorted(self.data_list)
        
        assert(len(self.data_list) > 0), "No data found for the specified split."
        return 
    
    def __len__(self):
        """Length of the dataset."""
        return len(self.data_list)

    def _load_sample(self, idx: int) -> dict:
        """Load a single sample from disk."""
        data_path = self.data_list[idx]
    
        # Load data from .npy files
        xyz = np.load(data_path / "coord.npy").astype(np.float32).reshape(-1, 3)
        intensity = np.load(data_path / "strength.npy").astype(np.float32).reshape(-1, 1)

        data = {
            "xyz": xyz,
            "intensity": intensity
        }

        if (data_path / "segment.npy").exists() and self.metadata.task_type == TaskType.SEGMENTATION:
            label = np.load(data_path / "segment.npy").astype(np.int32).reshape(-1, 1)
            data["label"] = label
        
        if (data_path / "boxes.npy").exists() and self.metadata.task_type == TaskType.DETECTION:
            boxes = np.load(data_path / "boxes.npy").astype(np.float32)
            data["box"] = boxes
            boxes_additional = np.load(data_path / "boxes_additional.npy").astype(np.int32)
            data["box_additional"] = boxes_additional
            instance = np.load(data_path / "instance.npy").astype(np.int32).reshape(-1, 1)
            data["instance"] = instance
            box_instances = np.load(data_path / "box_instance.npy").reshape(-1, 1)
            sample["box_instance"] = box_instances

        return data

if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    metadata = WAYMO_METADATA
    path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "waymo"

    print("Loading dataset from: ", path.absolute())
    dataset = WaymoDataset(root_dir=path, metadata=metadata,split="train")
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
        label=labels,
        box=sample.get("box", None),
        instance=sample.get("instance", None),
        label_names=metadata.labels.names)