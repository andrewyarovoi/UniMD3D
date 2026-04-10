from pathlib import Path
from UniMD3D.datasets.individual.kitti.dataset import KITTI_Dataset
from UniMD3D.datasets.augmentations.augments import *
from UniMD3D.config.conditional_print import conditional_print

conditional_print("Loading KITTI...")

_dataset_path = Path(__file__).resolve().parent.parent.parent.parent.parent / "data" / "kitti"

_augs = [
    FovCrop(fov_degree=90.04),
    RandomRotate(angle_ranges=[('z', (-1.0, 1.0))], p=0.5),
    PointClip(min_bound=[-35.2, -35.2, -4], max_bound=[35.2, 35.2, 2]),
    IgnorePointsOutsideRange(max_range=200.0),
    RandomScale(scale=[0.9, 1.1]),
    RandomFlip(p=0.5),
    RandomJitter(sigma=0.005, clip=0.02),
    GridSample(grid_size=0.05, hash_type="fnv", mode="train", return_grid_coord=True),
    FilterBoxesBelowCount(min_count=5),
    FilterIgnoredBoxes(),
    HistogramEqualization(lower_cutoff=(0.00, 0.05), upper_cutoff=(0.95, 0.97)),
    ToTensor()
]

kitti_train_dataset = KITTI_Dataset(root_dir=_dataset_path, split="train", augmentations=_augs)

if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    sample = kitti_train_dataset[1]

    print(f"Dataset length: {len(kitti_train_dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", kitti_train_dataset.metadata.labels.names)

    PointCloudViewer(
        sample["xyz"].to("cpu").numpy(),
        intensity=sample["intensity"].to("cpu").numpy(),
        box=sample["box"].to("cpu").numpy(), 
        label_names=kitti_train_dataset.metadata.labels.names)