from UniMD3D.datasets.core.base_dataset import BasePointCloudDataset
from UniMD3D.datasets.individual.kitti.metadata import KITTI_METADATA
from pathlib import Path
import numpy as np

class KITTI_Dataset(BasePointCloudDataset):
    """Dataset class for KITTI dataset."""

    def __init__(self, root_dir: str, split: str = "train", metadata=KITTI_METADATA, augmentations=None):
        super().__init__(root_dir, metadata, augmentations=augmentations)
        self.split = split

        self._get_data_list()

    def _get_data_list(self) -> None:
        """Generate a list of file paths for the specified split."""
        
        if isinstance(self.split, str):
            if self.split == "train" or self.split == "val" or self.split == "test":
                split_path = Path(self.root_dir) / self.split
                self.data_list = [subdir for subdir in split_path.iterdir() if subdir.is_dir()]
            else:
                raise NotImplementedError("KITTI dataset only supports 'train', 'val', and 'test' splits.")
        elif isinstance(self.split, list):
            self.data_list = []
            for split in self.split:
                if split == "train" or split == "val" or split == "test":
                    split_path = Path(self.root_dir) / split
                    self.data_list += [subdir for subdir in split_path.iterdir() if subdir.is_dir()]
                else:
                    raise NotImplementedError("KITTI dataset only supports 'train', 'val', and 'test' splits.")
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
        intensity = np.load(data_path / "intensity.npy").astype(np.float32).reshape(-1, 1)
        instance = np.load(data_path / "instance.npy").astype(np.int32).reshape(-1, 1)

        sample = {
            "xyz": xyz,
            "intensity": intensity,
            "instance": instance
        }

        if (data_path / "boxes.npy").exists():
            boxes = np.load(data_path / "boxes.npy").astype(np.float32).reshape(-1, 11)
            sample["box"] = boxes
            box_instances = np.load(data_path / "box_instance.npy").reshape(-1, 1)
            sample["box_instance"] = box_instances
        
        return sample
    
if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    metadata = KITTI_METADATA
    path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "kitti"

    print("Loading dataset from: ", path.absolute())
    dataset = KITTI_Dataset(root_dir=path, metadata=metadata, split="train")
    sample = dataset[0]

    print(f"Dataset length: {len(dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", metadata.labels.names)

    PointCloudViewer(
        sample["xyz"],
        intensity=sample["intensity"],
        instance=sample["instance"],
        box=sample.get("box", None),
        label_names=metadata.labels.names)