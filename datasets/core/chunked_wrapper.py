from typing import Tuple
import numpy as np
from pathlib import Path
import json
from datetime import datetime
from tqdm import tqdm
import logging
import hashlib

from UniMD3D.datasets.core.base_dataset import BasePointCloudDataset
from UniMD3D.tools.misc.chunk_data import chunk_sample

class ChunkWrapper(BasePointCloudDataset):
    """
    Wraps a base point cloud dataset to provide chunked samples for efficient loading.
    Chunks are cached on disk to avoid recomputation.
    """
    def __init__(self, dataset, chunk_size: int):
        super().__init__(dataset.root_dir, dataset.metadata, augmentations=dataset.augmentations)
        self.chunk_size = chunk_size
        dataset.augmentations = None  # Disable augmentations for base dataset

        # Ensure chunked data exists or generate it
        self._ensure_chunks_exist(dataset)

        # Sorted list of chunk directories
        self.data_list = sorted([p for p in self.chunk_dir.iterdir() if p.is_dir()])

    def _ensure_chunks_exist(self, dataset):
        """Checks for existing chunks matching current settings; generates them if missing."""
        if len(dataset) == 0:
            raise ValueError("Dataset is empty. Cannot generate chunks.")

        logging.info(f"Checking that chunked data exists for {dataset.metadata.name} dataset...")
        
        logging.info(f"Generating dataset hash for change detection...")
        dataset_hash = self._hash_samples(dataset)
        chunk_base_path = dataset.root_dir / "chunks"

        # Current chunking parameters for hash comparison
        self.current_settings = {
            "chunk_size": self.chunk_size,
            "dataset_length": len(dataset),
            "dataset_hash": dataset_hash
        }

        not_found, self.chunk_dir = self._find_matching_chunk_dir(chunk_base_path, self.current_settings)

        if not_found:
            logging.info(f"Matching chunked data not found. Generating new chunks at {self.chunk_dir}")
            self._generate_chunks(dataset)
        else:
            logging.info(f"Using existing chunked data at {self.chunk_dir}")

        # Refresh list of chunks
        self.data_list = sorted([p for p in self.chunk_dir.iterdir() if p.is_dir()])

    def _generate_chunks(self, dataset):
        """Generates chunked samples and saves them to disk."""
        idx_width = len(str(len(dataset)))

        for idx in tqdm(range(len(dataset)), desc="Chunking"):
            samples = chunk_sample(dataset[idx], self.chunk_size, self.metadata.labels.ignore_idx)
            chunk_width = len(str(len(samples)))

            for i, sample in enumerate(samples):
                # Construct directory for each chunk
                chunk_dir = self.chunk_dir / f"sample_{(idx+1):0{idx_width}d}_chunk_{(i+1):0{chunk_width}d}"
                chunk_dir.mkdir(parents=True, exist_ok=False)

                # Save each field as .npy
                for key, value in sample.items():
                    # Use int32 for indices and float32 for point clouds to save memory
                    if isinstance(value, np.ndarray):
                        dtype = np.float32 if value.dtype == np.float64 else value.dtype
                        np.save(chunk_dir / f"{key}.npy", value.astype(dtype, copy=False))
                    else:
                        np.save(chunk_dir / f"{key}.npy", value)

        # Save current chunking settings
        settings_file = self.chunk_dir / "settings.json"
        with open(settings_file, "w", encoding="utf-8") as f:
            json.dump(self.current_settings, f, indent=2)

    def _hash_samples(self, dataset):
        """
        Computes a hash of the dataset shape and first few points of selected samples
        to detect changes.
        """
        sample_indices = [0, -1]  # first and last sample
        hasher = hashlib.sha256()
        hasher.update(str(len(dataset)).encode('utf-8'))

        for idx in sample_indices:
            sample = dataset[idx]['xyz']
            hasher.update(str(sample.shape).encode('utf-8'))
            # Limit to first 10k points for memory efficiency
            hasher.update(sample[:10000].tobytes(order='C'))
            del sample  # Free memory

        return hasher.hexdigest()

    def _find_matching_chunk_dir(self, base_path: Path, current_settings: dict) -> Tuple[bool, Path]:
        """
        Searches for an existing chunk directory with matching settings.
        Returns (not_found_flag, path_to_chunks)
        """
        if base_path.exists():
            for subdir in base_path.iterdir():
                if subdir.is_dir():
                    settings_file = subdir / "settings.json"
                    if settings_file.exists():
                        try:
                            with open(settings_file, "r", encoding="utf-8") as f:
                                existing_settings = json.load(f)
                            if existing_settings == current_settings:
                                return False, subdir  # Found match
                        except json.JSONDecodeError:
                            continue  # Skip invalid JSON files

        # No matching directory found; create a new one
        new_dir_name = datetime.now().strftime("chunks_%Y%m%d_%H%M%S")
        new_dir_path = base_path / new_dir_name
        new_dir_path.mkdir(parents=True, exist_ok=False)
        return True, new_dir_path

    def __len__(self):
        return len(self.data_list)

    def _load_sample(self, idx: int):
        """Loads a single chunk from disk."""
        data_path = self.data_list[idx]
        sample = {}
        for file in data_path.iterdir():
            if file.suffix == ".npy":
                key = file.stem
                sample[key] = np.load(file)
        return sample


if __name__ == "__main__":
    # Example usage
    from UniMD3D.datasets.individual.sensat_urban.dataset import SensatUrbanDataset
    from UniMD3D.tools.misc.visualize import PointCloudViewer

    logging.basicConfig(level=logging.DEBUG)

    root_dir = Path(__file__).resolve().parent.parent.parent / "data" / "sensat_urban"
    dataset = SensatUrbanDataset(root_dir=root_dir, split="train")
    chunk_size = 1000000  # Number of points per chunk

    chunked_dataset = ChunkWrapper(dataset, chunk_size=chunk_size)
    sample = chunked_dataset[0]

    print(f"Original dataset length: {len(dataset)}")
    print(f"Chunked dataset length: {len(chunked_dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", dataset.metadata.labels.names)

    labels = sample["dataset_metadata"].labels.to_internal_idx(sample["label"])
    PointCloudViewer(
        sample["xyz"],
        color=sample["color"],
        label= labels if "label" in sample else None, 
        label_names=dataset.metadata.labels.names)