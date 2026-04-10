from UniMD3D.datasets.core.base_dataset import BasePointCloudDataset
from UniMD3D.datasets.individual.arkitscenes.metadata import ARKit_SCENES_METADATA
from pathlib import Path
import numpy as np

class ARKitScenesDataset(BasePointCloudDataset):
    """Dataset class for ARKitScenes dataset."""

    def __init__(self, root_dir: str, split: str = "train", metadata=ARKit_SCENES_METADATA, augmentations=None):
        super().__init__(root_dir, metadata, augmentations=augmentations)
        self.split = split

        self._get_data_list()

    def _get_data_list(self) -> None:
        """Generate a list of file paths for the specified split."""
        
        if isinstance(self.split, str):
            if self.split == "train":
                split_dirs = ["Training"]
            elif self.split == "val":
                split_dirs = ["Validation"]
            else:
                raise NotImplementedError
        elif isinstance(self.split, list):
            split_dirs = []
            if "train" in self.split:
                split_dirs.append("Training")
            if "val" in self.split:
                split_dirs.append("Validation")
            if not split_dirs:
                raise NotImplementedError
        else:
            raise NotImplementedError

        self.data_list = []
        for split_dir in split_dirs:
            split_path = Path(self.root_dir) / split_dir
            data_list = [subdir for subdir in split_path.iterdir() if subdir.is_dir()]
            self.data_list.extend(data_list)

        self.data_list = sorted(self.data_list)

        assert(len(self.data_list) > 0), "No data found for the specified split."
        return

    def __len__(self):
        """Length of the dataset."""
        return len(self.data_list)

    def _load_sample(self, idx: int) -> dict:
        """Load a single sample from disk."""
        data_path = Path(self.data_list[idx])
        
        # Load data from .bin file
        xyz = np.load(data_path / "coord.npy")
        color = np.load(data_path / "color.npy").reshape(-1, 3)
        normal = np.load(data_path / "normal.npy").reshape(-1, 3)
        boxes = np.load(data_path / "boxes.npy").reshape(-1, 11)
        instance = np.load(data_path / "instance.npy").reshape(-1, 1)
        box_instances = np.load(data_path / "box_instance.npy").reshape(-1, 1)

        return {
            "xyz": xyz,
            "color": color,
            "normal": normal,
            "box": boxes,
            "instance": instance,
            "box_instance": box_instances
        }
    
if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    metadata = ARKit_SCENES_METADATA
    path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "arkitscenes"

    print("Loading dataset from: ", path.absolute())
    dataset = ARKitScenesDataset(root_dir=path, metadata=metadata,split="train")
    sample = dataset[0]

    print(f"Dataset length: {len(dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", metadata.labels.names)

    PointCloudViewer(
        sample["xyz"],
        color=sample["color"], 
        normal=sample["normal"], 
        box=sample["box"],
        instance=sample["instance"],
        label_names=metadata.labels.names)