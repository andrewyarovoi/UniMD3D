from UniMD3D.datasets.core.base_dataset import BasePointCloudDataset
from UniMD3D.datasets.individual.s3dis.metadata import S3DIS_METADATA
from pathlib import Path
import numpy as np

class S3DISDataset(BasePointCloudDataset):
    """Dataset class for S3DIS dataset."""

    def __init__(self, root_dir: str, split: str = "train", metadata=S3DIS_METADATA, augmentations=None):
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
        
        split_dirs = {
            "train": ["Area_1", "Area_2", "Area_3", "Area_4", "Area_6"],
            "val": ["Area_5"]
        }

        if isinstance(self.split, str):
            if self.split in split_dirs:
                self.data_list = [
                    subdir                   
                    for area in split_dirs[self.split]
                    for subdir in (Path(self.root_dir) / area).iterdir() if subdir.is_dir()
                ]
            else:
                raise NotImplementedError("S3DIS dataset only supports 'train' and 'val' splits for segmentation.")
        elif isinstance(self.split, list):
            self.data_list = []
            for split in self.split:
                if split in split_dirs:
                    self.data_list.extend([
                        subdir                   
                        for area in split_dirs[split]
                        for subdir in (Path(self.root_dir) / area).iterdir() if subdir.is_dir()
                    ])
                else:
                    raise NotImplementedError("S3DIS dataset only supports 'train' and 'val' splits for segmentation.")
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
        label = np.load(data_path / "segment.npy").astype(np.int32).reshape(-1, 1)
        instance = np.load(data_path / "instance.npy").astype(np.int32).reshape(-1, 1)
        box_instances = np.load(data_path / "box_instance.npy").reshape(-1, 1)

        data = {
            "xyz": xyz,
            "color": color,
            "normal": normal,
            "label": label,
            "instance": instance,
            "box_instance": box_instances
        }
        
        if (data_path / "boxes.npy").exists():
            boxes = np.load(data_path / "boxes.npy").astype(np.float32).reshape(-1, 11)
            data["box"] = boxes

        return data

if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    metadata = S3DIS_METADATA
    path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "s3dis"

    print("Loading dataset from: ", path.absolute())
    dataset = S3DISDataset(root_dir=path, metadata=metadata,split="train")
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