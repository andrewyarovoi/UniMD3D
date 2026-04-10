from UniMD3D.datasets.core.base_dataset import BasePointCloudDataset
from UniMD3D.datasets.individual.aevascenes.metadata import AEVA_SCENES_METADATA
from pathlib import Path
import numpy as np

class AevaScenesDataset(BasePointCloudDataset):
    """Dataset class for AevaScenes dataset."""

    def __init__(self, root_dir: str, split: str = "train", metadata=AEVA_SCENES_METADATA, augmentations=None):
        super().__init__(root_dir, metadata, augmentations=augmentations)
        self.split = split

        self._get_data_list()

    def _get_data_list(self) -> None:
        """Generate a list of file paths for the specified split."""
        
        if isinstance(self.split, str):
            if self.split not in ["train", "test"]:
                raise NotImplementedError
            split_dirs = [self.split]
        elif isinstance(self.split, list):
            for split in self.split:
                if split not in ["train", "test"]:
                    raise NotImplementedError
            split_dirs = self.split
        else:
            raise NotImplementedError

        self.data_list = []
        for split_dir in split_dirs:
            split_path = Path(self.root_dir) / split_dir

            data_list = [
                subsubdir
                for subdir in split_path.iterdir() if subdir.is_dir()
                for subsubdir in subdir.iterdir() if subsubdir.is_dir()
            ]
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
        intensity = np.load(data_path / "reflectivity.npy").reshape(-1, 1)
        velocity = np.load(data_path / "velocity.npy").reshape(-1, 1)
        label = np.load(data_path / "labels.npy").reshape(-1, 1)
        instance = np.load(data_path / "instance.npy").reshape(-1, 1)
        boxes = np.load(data_path / "boxes.npy").reshape(-1, 11)
        box_instances = np.load(data_path / "box_instance.npy").reshape(-1, 1)

        return {
            "xyz": xyz,
            "intensity": intensity,
            "velocity": velocity,
            "label": label,
            "instance": instance,
            "box": boxes,
            "box_instance": box_instances
        }
    
if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    metadata = AEVA_SCENES_METADATA
    path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "aevascenes"

    print("Loading dataset from: ", path.absolute())
    dataset = AevaScenesDataset(root_dir=path, metadata=metadata,split="train")
    sample = dataset[0]

    print(f"Dataset length: {len(dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", metadata.labels.names)

    PointCloudViewer(
        sample["xyz"],
        intensity=sample["intensity"], 
        velocity=sample["velocity"], 
        label=sample["dataset_metadata"].labels.to_internal_idx(sample["label"]),
        instance=sample["instance"],
        box=sample["box"], 
        label_names=metadata.labels.names)