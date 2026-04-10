from UniMD3D.datasets.core.base_dataset import BasePointCloudDataset
from UniMD3D.datasets.individual.semantic_kitti.metadata import SEM_KITTI_METADATA
from pathlib import Path
import numpy as np

class SemanticKITTIDataset(BasePointCloudDataset):
    """Dataset class for SemanticKITTI dataset."""

    def __init__(self, root_dir: str, split: str = "train", metadata=SEM_KITTI_METADATA, augmentations=None):
        super().__init__(root_dir, metadata, augmentations=augmentations)
        self.split = split

        self._get_data_list()

    def _get_data_list(self) -> None:
        """Generate a list of file paths for the specified split."""
        
        split2seq = dict(
            train=[0, 1, 2, 3, 4, 5, 6, 7, 9, 10],
            val=[8],
            test=[11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
        )
        if isinstance(self.split, str):
            seq_list = split2seq[self.split]
        elif isinstance(self.split, list):
            seq_list = []
            for split in self.split:
                seq_list += split2seq[split]
        else:
            raise NotImplementedError

        self.data_list = []
        for seq in seq_list:
            seq = str(seq).zfill(2)
            seq_folder = Path(self.root_dir) / "dataset" / "sequences" / seq
            assert seq_folder.exists(), f"Sequence folder missing: {seq_folder}"
            velodyne_dir = seq_folder / "velodyne"
            labels_dir = seq_folder / "labels"
            assert velodyne_dir.exists(), f"Velodyne folder missing: {velodyne_dir}"
            if (self.split != "test"):
                assert labels_dir.exists(), f"Labels folder missing: {labels_dir}"
            for bin_path in velodyne_dir.glob("*.bin"):
                label_path = labels_dir / (bin_path.stem + ".label")
                if not label_path.exists():
                    self.data_list.append((str(bin_path), None))
                else:
                    self.data_list.append((str(bin_path), str(label_path)))
        
        self.data_list = sorted(self.data_list)
        
        assert(len(self.data_list) > 0), "No data found for the specified split."
        return 
    
    def __len__(self):
        """Length of the dataset."""
        return len(self.data_list)

    def _load_sample(self, idx: int) -> dict:
        """Load a single sample from disk."""
        data_path, label_path = self.data_list[idx]

        # Load data from .bin file
        cloud = np.fromfile(data_path, dtype=np.float32).reshape(-1, 4)
        xyz = cloud[:, :3]
        intensity = cloud[:, 3].reshape(-1, 1)

        if label_path is None:
            return {
                "xyz": xyz,
                "intensity": intensity
            }
        else:
            # Load labels from .label file
            label = np.fromfile(label_path, dtype=np.int32).reshape(-1, 1)
            label = (label & 0xFFFF).astype(np.int32)  # Remove instance info

            return {
                "xyz": xyz,
                "intensity": intensity,
                "label": label
            }
    
if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    metadata = SEM_KITTI_METADATA
    path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "semantic_kitti"

    print("Loading dataset from: ", path.absolute())
    dataset = SemanticKITTIDataset(root_dir=path, metadata=metadata,split="train")
    sample = dataset[0]

    print(f"Dataset length: {len(dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", metadata.labels.names)

    PointCloudViewer(
        sample["xyz"],
        intensity=sample["intensity"],
        label=sample["dataset_metadata"].labels.to_internal_idx(sample["label"]), 
        label_names=metadata.labels.names)