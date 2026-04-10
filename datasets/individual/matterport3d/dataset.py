from UniMD3D.datasets.core.base_dataset import BasePointCloudDataset
from UniMD3D.datasets.individual.matterport3d.metadata import MATERPORT3D_METADATA
from pathlib import Path
import numpy as np

class Matterport3DDataset(BasePointCloudDataset):
    """Dataset class for Matterport3D dataset."""

    def __init__(self, root_dir: str, split: str = "train", metadata=MATERPORT3D_METADATA, augmentations=None):
        super().__init__(root_dir, metadata, augmentations=augmentations)
        self.split = split

        self._get_data_list()

    def _get_paths_with_segment(self, root_dir, split) -> list:
        """Get all file paths to subdirs that contain segmentation labels."""
        split_path = Path(root_dir) / split
        return sorted(
            [subdir for subdir in split_path.iterdir() if subdir.is_dir() and (subdir / "segment.npy").exists()]
        )

    def _get_data_list(self) -> None:
        """Generate a list of file paths for the specified split."""
        
        if isinstance(self.split, str):
            if self.split == "train" or self.split == "val" or self.split == "test":
                self.data_list = self._get_paths_with_segment(self.root_dir, self.split)
            else:
                raise NotImplementedError("Matterport3D dataset only supports 'train', 'val', and 'test' splits for segmentation.")
        elif isinstance(self.split, list):
            self.data_list = []
            for split in self.split:
                if split == "train" or split == "val":
                    self.data_list += self._get_paths_with_segment(self.root_dir, split)
                else:
                    raise NotImplementedError("Matterport3D dataset only supports 'train', 'val', and 'test' splits for segmentation.")
        else:
            raise NotImplementedError
        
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
        label = np.load(data_path / "segment.npy").astype(np.int32).reshape(-1, 1)

        return {
            "xyz": xyz,
            "color": color,
            "normal": normal,
            "label": label
        }

if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    metadata = MATERPORT3D_METADATA
    path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "matterport3d"

    print("Loading dataset from: ", path.absolute())
    dataset = Matterport3DDataset(root_dir=path, metadata=metadata,split="train")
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
        label_names=metadata.labels.names)