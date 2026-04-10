from UniMD3D.datasets.core.base_dataset import BasePointCloudDataset
from UniMD3D.datasets.individual.scannet.metadata import SCANNET200_METADATA, SCANNET20_METADATA, SCANNET20_AA_METADATA
from pathlib import Path
import numpy as np

class ScanNetDataset(BasePointCloudDataset):
    """Dataset class for ScanNet dataset."""

    def __init__(self, root_dir: str, split: str = "train", metadata=SCANNET200_METADATA, augmentations=None, subset: int = None):
        super().__init__(root_dir, metadata, augmentations=augmentations)
        self.split = split
        if subset is not None:
            assert subset in [1, 5, 10, 20], "subset must be 1, 5, 10, or 20"
        self.subset = subset

        if metadata.name == "ScanNet200":
            self.segment_name = "segment200.npy"
        elif metadata.name == "ScanNet20":
            self.segment_name = "segment20.npy"
        else:
            raise NotImplementedError("ScanNet dataset only supports 'ScanNet20' and 'ScanNet200'.")

        self._get_data_list()

    def _get_data_list(self) -> None:
        """Generate a list of file paths for the specified split."""
        
        def _get_split_data(split_name):
            split_path = Path(self.root_dir) / split_name
            if split_name == "train" and self.subset is not None:
                subset_file = Path(self.root_dir) / "tasks" / "scenes" / f"{self.subset}.txt"
                with open(subset_file, "r") as f:
                    scene_names = [line.strip() for line in f if line.strip()]
                return [split_path / scene_name for scene_name in scene_names if (split_path / scene_name).is_dir()]
            else:
                return [subdir for subdir in split_path.iterdir() if subdir.is_dir()]

        if isinstance(self.split, str):
            if self.split in ["train", "val", "test"]:
                self.data_list = _get_split_data(self.split)
            else:
                raise NotImplementedError("ScanNet++ dataset only supports 'train', 'val', and 'test' splits for segmentation.")
        elif isinstance(self.split, list):
            self.data_list = []
            for split in self.split:
                if split in ["train", "val", "test"]:
                    self.data_list += _get_split_data(split)
                else:
                    raise NotImplementedError("ScanNet++ dataset only supports 'train', 'val', and 'test' splits for segmentation.")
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
        color = np.load(data_path / "color.npy").astype(np.float32).reshape(-1, 3)
        normal = np.load(data_path / "normal.npy").astype(np.float32).reshape(-1, 3)

        sample = {
            "xyz": xyz,
            "color": color,
            "normal": normal
        }

        if (data_path / self.segment_name).exists():
            label = np.load(data_path / self.segment_name).astype(np.int32).reshape(-1, 1)
            sample["label"] = label
        
        if (data_path / "boxes.npy").exists() and self.segment_name == "segment20.npy":
            box = np.load(data_path / "boxes.npy").astype(np.float32).reshape(-1, 11)
            sample["box"] = box
            instance = np.load(data_path / "instance.npy").astype(np.int32).reshape(-1, 1)
            sample["instance"] = instance
            box_instances = np.load(data_path / "box_instance.npy").reshape(-1, 1)
            sample["box_instance"] = box_instances

        return sample

if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    metadata = SCANNET20_METADATA
    path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "scannet"

    print("Loading dataset from: ", path.absolute())
    dataset = ScanNetDataset(root_dir=path, metadata=metadata,split="train")
    sample = dataset[0]

    print(f"Dataset length: {len(dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", metadata.labels.names)

    PointCloudViewer(
        sample["xyz"],
        color=sample["color"], 
        normal=sample["normal"], 
        label=sample["dataset_metadata"].labels.to_internal_idx(sample["label"]),
        box=sample.get("box", None), 
        instance=sample.get("instance", None),
        label_names=metadata.labels.names)