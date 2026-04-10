from pathlib import Path
from UniMD3D.datasets.individual.waymo.dataset import WaymoDataset, WAYMO_METADATA
from UniMD3D.datasets.augmentations.augments import *
from UniMD3D.config.conditional_print import conditional_print

conditional_print("Loading Waymo Open Dataset (segmentation)...")

_dataset_path = Path(__file__).resolve().parent.parent.parent.parent.parent / "data" / "waymo"

_augs = [
    RandomRotate(angle_ranges=[('z', (-1.0, 1.0))], p=0.5),
    PointClip(min_bound=(-75.2, -75.2, -4), max_bound=(75.2, 75.2, 2)),
    RandomScale(scale=[0.9, 1.1]),
    RandomFlip(p=0.5),
    RandomJitter(sigma=0.005, clip=0.02),
    GridSample(grid_size=0.05, hash_type="fnv", mode="train", return_grid_coord=True),
    HistogramEqualization(lower_cutoff=(0.00, 0.05), upper_cutoff=(0.92, 0.97)),
    ToTensor()
]

_val_augs = [
    PointClip(min_bound=(-75.2, -75.2, -4), max_bound=(75.2, 75.2, 2)),
    GridSample(grid_size=0.05, hash_type="fnv", mode="train", return_grid_coord=True, return_inverse=True),
    HistogramEqualization(),
    ToTensor()
]

waymo_train_dataset = WaymoDataset(root_dir=_dataset_path, split="train", metadata=WAYMO_METADATA, augmentations=_augs)
waymo_val_dataset = WaymoDataset(root_dir=_dataset_path, split="val", metadata=WAYMO_METADATA, augmentations=_val_augs)

if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    sample = waymo_train_dataset[0]
    print(f"Dataset length: {len(waymo_train_dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", waymo_train_dataset.metadata.labels.names)

    labels = sample["dataset_metadata"].labels.to_internal_idx(sample["label"])
    PointCloudViewer(
        sample["xyz"].to("cpu").numpy(),
        intensity=sample["intensity"].to("cpu").numpy(), 
        label=labels.to("cpu").numpy(),
        label_names=waymo_train_dataset.metadata.labels.names)