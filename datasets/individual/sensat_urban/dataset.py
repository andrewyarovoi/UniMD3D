from UniMD3D.datasets.core.base_dataset import BasePointCloudDataset
from UniMD3D.datasets.individual.sensat_urban.metadata import SENSAT_URBAN_METADATA
from pathlib import Path
import numpy as np

class SensatUrbanDataset(BasePointCloudDataset):
    """Dataset class for SensatUrban dataset."""

    def __init__(self, root_dir: str, split: str = "train", metadata=SENSAT_URBAN_METADATA, augmentations=None):
        super().__init__(root_dir, metadata, augmentations=augmentations)
        self.split = split

        self._get_data_list()

    def _get_data_list(self) -> None:
        """Generate a list of file paths for the specified split."""
        
        if isinstance(self.split, str):
            if self.split == "train" or self.split == "test":
                split_path = Path(self.root_dir) / self.split
                self.data_list = [subdir for subdir in split_path.iterdir() if subdir.is_dir()]
            else:
                raise NotImplementedError("SensatUrban dataset only supports 'train' and 'test' splits for segmentation.")
        elif isinstance(self.split, list):
            self.data_list = []
            for split in self.split:
                if split == "train" or split == "test":
                    split_path = Path(self.root_dir) / split
                    self.data_list += [subdir for subdir in split_path.iterdir() if subdir.is_dir()]
                else:
                    raise NotImplementedError("SensatUrban dataset only supports 'train' and 'test' splits for segmentation.")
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
        xyz = np.load(data_path / "points.npy").astype(np.float32).reshape(-1, 3)
        color = np.load(data_path / "colors.npy").astype(np.float32).reshape(-1, 3) / 255
        if (data_path / "labels.npy").exists():
            label = np.load(data_path / "labels.npy").astype(np.int32).reshape(-1, 1)

            return {
                "xyz": xyz,
                "color": color,
                "label": label
            }
        else:
            return {
                "xyz": xyz,
                "color": color,
            }

if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    metadata = SENSAT_URBAN_METADATA
    path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "sensat_urban"

    print("Loading dataset from: ", path.absolute())
    dataset = SensatUrbanDataset(root_dir=path, metadata=metadata,split="train")
    sample = dataset[0]

    print(f"Dataset length: {len(dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", metadata.labels.names)

    PointCloudViewer(
        sample["xyz"],
        color=sample["color"],
        label= sample["dataset_metadata"].labels.to_internal_idx(sample["label"]) if "label" in sample else None, 
        label_names=metadata.labels.names)