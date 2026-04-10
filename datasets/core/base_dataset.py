from torch.utils.data import Dataset
from typing import Dict, List, Union, Optional, Callable
from pathlib import Path
from torch.utils.data.dataloader import default_collate
import copy

from UniMD3D.datasets.core.metadata import DatasetMetadata

class BasePointCloudDataset(Dataset):
    """
    Base abstract dataset class for point cloud datasets.
    Subclasses must implement the dataset-specific data loading logic.

    Responsibilities:
      - Provides a consistent interface for accessing dataset samples.
      - Applies field-targeted augmentations if defined.
      - Stores dataset metadata describing available fields and classes.

    Each subclass should implement:
      - __len__: return number of samples.
      - _load_sample(idx): dataset-specific logic to load raw data (sample indexing should be deterministic)

    The __getitem__ method handles:
      - loading a sample via _load_sample
      - applying augmentations
      - returning a dictionary mapping field names to tensors
      - injection of metadata into samples
    """

    def __init__(
            self, 
            root_dir: Union[Path, str], 
            metadata: DatasetMetadata, 
            augmentations: Optional[List[Callable[[dict], dict]]] = None):
        """
        Parameters
        ----------
        root_dir : Union[Path, str]
            Path to dataset root.
        metadata : DatasetMetadata
            Metadata describing this dataset (fields, class names, etc.)
        augmentations : Optional[List[Callable[[dict], dict]]]
            Optional list of augmentation callables. Each takes and returns a sample_dict.
        """
        super().__init__()
        self.root_dir = Path(root_dir) if not isinstance(root_dir, Path) else root_dir
        self.metadata = metadata
        self.augmentations = augmentations or []

    def __len__(self):
        """Must be implemented in subclass."""
        raise NotImplementedError("Subclasses must implement __len__()")

    def _load_sample(self, idx: int) -> dict:
        """
        Dataset-specific method to load a single sample from disk.

        Should return:
            sample_dict: dict[str, torch.Tensor]
                Maps field names (e.g., "xyz", "intensity") to tensors.
                Example:
                    {
                        "xyz": FloatTensor [N, 3],
                        "intensity": FloatTensor [N, 1],
                        "label": LongTensor [N, 1],
                    }
        """
        raise NotImplementedError("Subclasses must implement _load_sample()")

    def __getitem__(self, idx: int) -> dict:
        """
        Load a single sample and apply augmentations (if any).

        Returns
        -------
        sample_dict : dict[str, torch.Tensor]
            A mapping from field names to tensors, post-augmentation.
        """
        sample = self._load_sample(idx)
        sample["dataset_metadata"] = copy.deepcopy(self.metadata)

        # Apply dataset-specific augmentations (if provided)
        if self.augmentations:
            sample = self.apply_augmentations(sample)

        return sample

    def apply_augmentations(self, sample_dict: dict) -> dict:
        """
        Apply each augmentation in sequence.
        Augmentations can target specific fields and skip missing ones.
        """
        for aug in self.augmentations:
            sample_dict = aug(sample_dict)
        return sample_dict

    @property
    def fields(self) -> List[str]:
        """List of field names available in this dataset."""
        return self.metadata.fields
    
    @property
    def field_dims(self) -> Dict[str, int]:
        """Dictionary mapping field names to their dimensions."""
        return self.metadata.field_dims
