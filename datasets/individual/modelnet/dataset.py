from tqdm import tqdm
from UniMD3D.datasets.core.base_dataset import BasePointCloudDataset
from UniMD3D.datasets.individual.modelnet.metadata import MODELNET40_METADATA
from pathlib import Path
import numpy as np
from pointops2.pointops2 import furthestsampling
import torch

class ModelNetDataset(BasePointCloudDataset):
    """Dataset class for ModelNet40 dataset."""

    def __init__(self, 
                 root_dir: str, 
                 split: str = "train", 
                 num_points = 8192,
                 uniform_sampling: bool = True,
                 metadata=MODELNET40_METADATA, 
                 augmentations=None):
        super().__init__(root_dir, metadata, augmentations=augmentations)
        self.split = split
        self.num_points = num_points
        self.uniform_sampling = uniform_sampling

        if self.metadata.name == "ModelNet40":
            self.modelnet_prefix = "modelnet40_"
        elif self.metadata.name == "ModelNet10":
            self.modelnet_prefix = "modelnet10_"
        else:
            raise ValueError(f"Metadata name not supported: {self.metadata.name}")

        self._get_data_list()

    def _get_data_list(self) -> None:
        """Generate a list of file paths for the specified split."""
        if isinstance(self.split, str):
            split_path = Path(self.root_dir) / f"{self.modelnet_prefix}{self.split}.txt"
            if not split_path.exists():
                raise FileNotFoundError(f"Could not find: {split_path}")
            samples = np.loadtxt(split_path, dtype=str).tolist()
        elif isinstance(self.split, list):
            split_paths = [Path(self.root_dir) / f"{self.modelnet_prefix}{s}.txt" for s in self.split]
            for sp in split_paths:
                if not sp.exists():
                    raise FileNotFoundError(f"Could not find: {sp}")
            samples = np.concatenate([np.loadtxt(sp, dtype=str) for sp in split_paths]).tolist()

        self.categories = ["_".join(sample.split("_")[0:-1]) for sample in samples]
        self.labels = [self.metadata.labels.name_to_input_idx[cat] for cat in self.categories]
        
        # Create directory to store processed data
        folder_name = "modelnet40"
        if self.num_points is not None:
            folder_name += f"_{self.num_points}-points"
            if self.uniform_sampling:
                folder_name += "_uniform"
        else:
            folder_name += "_allpoints"
        self.processed_dir = Path(self.root_dir) / "processed" / folder_name
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.data_list = []

        # Create sampled clouds if they do not exist
        print(f"Processing {len(samples)} samples for split '{self.split}'...")
        for i, sample in enumerate(tqdm(samples, desc=f"Processing {self.split}", total=len(samples))):
            out_path = self.processed_dir / f"{sample}.npy"
            
            needs_generation = not out_path.exists()
            if not needs_generation:
                # Fast validation that checking the header and file-size matches using mmap
                try:
                    np.load(out_path, mmap_mode='r')
                except Exception:
                    print(f"\\nCorrupted cache file found at {out_path}, marking for regeneration.")
                    needs_generation = True

            if needs_generation:
                raw_path = Path(self.root_dir) / self.categories[i] / f"{sample}.txt"
                cloud = np.loadtxt(raw_path, delimiter=",").astype(np.float32).reshape(-1, 6)
                num_points = cloud.shape[0]

                if self.num_points is not None and num_points > self.num_points:
                    if self.uniform_sampling:
                        with torch.no_grad():
                            mask = furthestsampling(
                                torch.from_numpy(cloud[:, :3]).contiguous().cuda(),
                                torch.tensor([num_points], dtype=torch.int32, device='cuda'),
                                torch.tensor([self.num_points], dtype=torch.int32, device='cuda'),
                            )
                            cloud = cloud[mask.cpu().numpy().astype(np.int32).squeeze()]
                    else:
                        cloud = cloud[: self.num_points]

                # Atomic save to prevent corrupted files if process is interrupted
                tmp_path = out_path.with_name(out_path.stem + '.tmp.npy')
                np.save(tmp_path, cloud)
                tmp_path.replace(out_path)
            
            # Append to data list
            self.data_list.append(out_path)
        
        self.data_list = sorted(self.data_list)

        assert(len(self.data_list) > 0), "No data found for the specified split." 
    
    def __len__(self):
        """Length of the dataset."""
        return len(self.data_list)

    def _load_sample(self, idx: int) -> dict:
        """Load a single sample from disk."""
        data_path = self.data_list[idx]

        # Load data from .bin file
        cloud = np.load(data_path).reshape(-1, 6)
        xyz = cloud[:, :3]
        normal = cloud[:, 3:6]
        label = np.array(self.labels[idx]).astype(np.int32).reshape(1, 1)

        return {
            "xyz": xyz,
            "normal": normal,
            "label": label
        }

if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    metadata = MODELNET40_METADATA
    path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "modelnet"

    print("Loading dataset from: ", path.absolute())
    dataset = ModelNetDataset(root_dir=path, metadata=metadata,split="train")
    sample = dataset[0]

    print(f"Dataset length: {len(dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", metadata.labels.names)

    PointCloudViewer(
        sample["xyz"],
        normal=sample["normal"], 
        label=sample["dataset_metadata"].labels.to_internal_idx(sample["label"]), 
        label_names=metadata.labels.names)