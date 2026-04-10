from UniMD3D.datasets.core.base_dataset import BasePointCloudDataset
from UniMD3D.datasets.individual.rural_mini.metadata import RURAL_MINI_METADATA
from pathlib import Path
import numpy as np

class RuralMiniDataset(BasePointCloudDataset):
    """Dataset class for RuralMini dataset."""

    def __init__(self, root_dir: str, split: str = "train", metadata=RURAL_MINI_METADATA, augmentations=None):
        super().__init__(root_dir, metadata, augmentations=augmentations)
        self.split = split

        self._get_data_list()

    def _get_data_list(self) -> None:
        """Generate a list of file paths for the specified split."""
        
        valsplit = {
            "06": ["cloud_40", "cloud_181", "cloud_329", "cloud_581"],
            "07": ["cloud_24", "cloud_128", "cloud_206"],
            "08": ["cloud_679"],
            "10": ["cloud_36", "cloud_176", "cloud_240", "cloud_371", "cloud_451", "cloud_512", "cloud_596", "cloud_728"],
            "18": ["cloud_1157", "cloud_1309"]
        }

        include_train = False
        include_val = False

        if isinstance(self.split, str):
            if self.split == "train":
                include_train = True
            elif self.split == "val":
                include_val = True
            else:
                raise ValueError(f"Unknown split: {self.split}")
        elif isinstance(self.split, list):
            for value in self.split:
                if value not in ["train", "val"]:
                    raise ValueError(f"Unknown split value: {value}")
            if "train" in self.split:
                include_train = True
            if "val" in self.split:
                include_val = True
        else:
            raise NotImplementedError

        sequences_folder = Path(self.root_dir)/ "sequences"
        if not sequences_folder.is_dir():
            raise FileNotFoundError(f'Cannot find directory "sequences" in {sequences_folder}')
        seq_list = [d.name for d in sequences_folder.iterdir() if d.is_dir()]
        
        self.data_list = []
        for seq in seq_list:
            seq_folder = sequences_folder / seq
            assert seq_folder.exists(), f"Sequence folder missing: {seq_folder}"
            
            velodyne_dir = seq_folder / "velodyne"
            labels_dir = seq_folder / "labels"
            assert velodyne_dir.exists(), f"Velodyne folder missing: {velodyne_dir}"
            assert labels_dir.exists(), f"Labels folder missing: {labels_dir}"
            
            for bin_path in velodyne_dir.glob("*.bin"):
                filename = bin_path.stem
                in_val = ((seq in valsplit) and (filename in valsplit[seq]))
                if (in_val and include_val) or ((not in_val) and include_train):
                    label_path = labels_dir / (bin_path.stem + ".label")
                    if not label_path.exists():
                        raise FileNotFoundError(f'Sequence {seq} missing label file: {label_path}')
                    self.data_list.append((str(bin_path), str(label_path)))

        self.data_list = sorted(self.data_list)

        assert(len(self.data_list) > 0), "No data found for the specified split." 
    
    def __len__(self):
        """Length of the dataset."""
        return len(self.data_list)

    def _load_sample(self, idx: int) -> dict:
        """Load a single sample from disk."""
        data_path, label_path = self.data_list[idx]

        # Load data from .bin file
        cloud = np.fromfile(data_path, dtype=np.float32).reshape(-1, 5)
        xyz = cloud[:, :3]
        intensity = cloud[:, 3].reshape(-1, 1)
        ambient = cloud[:, 4].reshape(-1, 1)
        
        # Load labels from .label file
        label = np.fromfile(label_path, dtype=np.int32).reshape(-1, 1)
        label = (label & 0xFFFF).astype(np.int32)  # Remove instance info

        return {
            "xyz": xyz,
            "intensity": intensity,
            "ambient": ambient,
            "label": label
        }

if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    metadata = RURAL_MINI_METADATA
    path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "rural_mini"

    print("Loading dataset from: ", path.absolute())
    dataset = RuralMiniDataset(root_dir=path, metadata=metadata,split="train")
    sample = dataset[0]

    print(f"Dataset length: {len(dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", metadata.labels.names)

    PointCloudViewer(
        sample["xyz"],
        intensity=sample["intensity"], 
        ambient=sample["ambient"], 
        label=sample["dataset_metadata"].labels.to_internal_idx(sample["label"]), 
        label_names=metadata.labels.names)