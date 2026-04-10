from pathlib import Path
from UniMD3D.datasets.individual.semantic_kitti.dataset import SemanticKITTIDataset
from UniMD3D.datasets.augmentations.augments import *
from UniMD3D.config.conditional_print import conditional_print

conditional_print("Loading SemanticKITTI...")

_dataset_path = Path(__file__).resolve().parent.parent.parent.parent.parent / "data" / "semantic_kitti"

_augs = [
    RandomRotate(angle_ranges=[('z', (-1.0, 1.0))], p=0.5),
    PointClip(min_bound=(-35.2, -35.2, -4), max_bound=(35.2, 35.2, 2)),
    RandomScale(scale=[0.9, 1.1]),
    RandomFlip(p=0.5),
    RandomJitter(sigma=0.005, clip=0.02),
    GridSample(grid_size=0.05, hash_type="fnv", mode="train", return_grid_coord=True),
    SphereCrop(sample_rate=0.8, mode="random"),
    SphereCrop(point_max=120000, mode="random"),
    HistogramEqualization(lower_cutoff=(0.00, 0.05), upper_cutoff=(0.95, 0.97)),
    ToTensor()
]

_val_augs = [
    PointClip(min_bound=(-35.2, -35.2, -4), max_bound=(35.2, 35.2, 2)),
    GridSample(grid_size=0.05, hash_type="fnv", mode="train", return_grid_coord=True, return_inverse=True),
    HistogramEqualization(),
    ToTensor()
]

semantic_kitti_train_dataset = SemanticKITTIDataset(root_dir=_dataset_path, split="train", augmentations=_augs)
semantic_kitti_val_dataset = SemanticKITTIDataset(root_dir=_dataset_path, split="val", augmentations=_val_augs)

if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    sample = semantic_kitti_train_dataset[0]
    print(f"Dataset length: {len(semantic_kitti_train_dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", semantic_kitti_train_dataset.metadata.labels.names)

    labels = sample["dataset_metadata"].labels.to_internal_idx(sample["label"])
    PointCloudViewer(
        sample["xyz"].to("cpu").numpy(),
        intensity=sample["intensity"].to("cpu").numpy(), 
        label=labels.to("cpu").numpy(),
        label_names=semantic_kitti_train_dataset.metadata.labels.names)