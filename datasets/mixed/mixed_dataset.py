from UniMD3D.datasets.core.base_dataset import BasePointCloudDataset
from torch.utils.data import ConcatDataset
from typing import List
import torch

class MixedDataset(ConcatDataset):
    """
    A dataset that combines multiple point cloud datasets into one unified dataset.
    Extends ConcatDataset to handle metadata merging and label mapping.
    """

    def __init__(self, datasets: List[BasePointCloudDataset]):
        super().__init__(datasets)

        # Merge field_dims alphabetically, check consistency
        self.field_dims= self.merge_fields(datasets)

    @property
    def fields(self) -> List[str]:
        """List of field names available in this dataset."""
        return list(self.field_dims.keys())
    
    @property
    def num_datasets(self) -> int:
        """Number of datasets in this mixed dataset."""
        return len(self.datasets)
    
    @staticmethod
    def merge_fields(datasets):
        # Merge field_dims alphabetically, check consistency
        merged_field_dims = {}
        for ds in datasets:
            for f, dim in ds.metadata.field_dims.items():
                if f in merged_field_dims:
                    if merged_field_dims[f] != dim:
                        raise ValueError(
                            f"Field dimension mismatch for '{f}': {merged_field_dims[f]} vs {dim} "
                            f"in dataset '{ds.metadata.name}'"
                        )
                else:
                    merged_field_dims[f] = dim

        # Sort field order into alphabetical
        return {f: merged_field_dims[f] for f in sorted(merged_field_dims.keys())}

    @staticmethod
    def merge_labels(datasets):
        # Merge label_set alphabetically
        combined_class_names = set()
        for ds in datasets:
            combined_class_names.update(ds.metadata.labels.names)
        combined_class_names = sorted(list(combined_class_names))
        global_name_to_idx = {name: i for i, name in enumerate(combined_class_names)}
        dataset_mappings = {}
        for ds in datasets:
            mapping = [global_name_to_idx[name] for name in ds.metadata.labels.names]
            dataset_mappings[ds.metadata.name] = torch.tensor(mapping, dtype=torch.long)

        return combined_class_names, dataset_mappings
    
if __name__ == "__main__":
    from UniMD3D.config.datasets.individual.hm3d.default import hm3d_train_dataset as hm3d
    from UniMD3D.config.datasets.individual.scannet_20.default import scannet_20_train_dataset as scannet
    from UniMD3D.config.datasets.individual.semantic_kitti.default import semantic_kitti_train_dataset as semkitti

    datasets = [
        hm3d,
        scannet,
        semkitti
    ]

    print("Creating WeightedBatchSampler...")

    from UniMD3D.datasets.mixed.batch_sampler import WeightedBatchSampler
    mixed_sampler = WeightedBatchSampler(
        dataset_lengths=[len(ds) for ds in datasets], 
        batch_sizes=[3, 2, 4], 
        weights=[1.0, 2.0, 1.0])
    
    print("Creating MixedDataset...")
    mixed_dataset = MixedDataset(datasets=datasets)
    print ("Mixed dataset fields: ", mixed_dataset.fields)

    from torch.utils.data import DataLoader
    from UniMD3D.datasets.core.collate_fn import collate_fn
    dataloader = DataLoader(mixed_dataset, batch_sampler=mixed_sampler, collate_fn=collate_fn)

    print(f"Dataloader has {len(dataloader)} batches.")

    for batch in dataloader:
        print({k: type(v) for k, v in batch.items()})
        print(batch)
        break