# This file is meant to be used for debugging purposes only.
# It is not part of the main codebase and should not be used in production.
from UniMD3D.config.conditional_print import conditional_print

from UniMD3D.config.datasets.individual.s3dis.default import s3dis_train_dataset as s3dis
from UniMD3D.config.datasets.individual.scannet_20.default import scannet_20_train_dataset as scannet

datasets = [
    s3dis,
    scannet
]

conditional_print("Creating WeightedBatchSampler...")
from UniMD3D.datasets.mixed.batch_sampler import WeightedBatchSampler
# Using some dummy values for batch_sizes and weights for debugging purposes
mixed_sampler = WeightedBatchSampler(
    dataset_lengths=[len(ds) for ds in datasets], 
    batch_sizes=[2, 3], 
    weights=[1.0, 2.0],
    shuffle=True,
    seed=42)

conditional_print("Creating MixedDataset...")
from UniMD3D.datasets.mixed.mixed_dataset import MixedDataset
mixed_dataset = MixedDataset(datasets=datasets)
conditional_print ("Mixed dataset fields: ", mixed_dataset.fields)

from torch.utils.data import DataLoader
from UniMD3D.datasets.core.collate_fn import collate_fn
dataloader = DataLoader(mixed_dataset, batch_sampler=mixed_sampler, collate_fn=collate_fn)

if __name__ == "__main__":
    print(f"Dataloader has {len(dataloader)} batches.")
    print("Note that the cloud will likely display as a combination of multiple point clouds, due to batching.")
    print("This is expected behavior.")

    labels = sample["dataset_metadata"].labels.to_internal_idx(sample["label"])
    for batch in dataloader:
        from UniMD3D.tools.misc.visualize import PointCloudViewer
        PointCloudViewer(
            batch["xyz"].to("cpu").numpy(),
            color=batch["color"].to("cpu").numpy(), 
            normal=batch["normal"].to("cpu").numpy(),
            label=labels.to("cpu").numpy(),
            box=batch["box"].to("cpu").numpy() if "box" in batch else None,
            label_names=mixed_dataset.datasets[0].metadata.labels.names)
        break