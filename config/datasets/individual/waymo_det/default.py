from pathlib import Path
from UniMD3D.datasets.individual.waymo.dataset import WaymoDataset, WAYMO_DETECTION_METADATA
from UniMD3D.datasets.augmentations.augments import *
from UniMD3D.config.conditional_print import conditional_print

conditional_print("Loading Waymo Open Dataset (detection)...")

_dataset_path = Path(__file__).resolve().parent.parent.parent.parent.parent / "data" / "waymo"

_augs = [
    RandomRotate(angle_ranges=[('z', (-1.0, 1.0))], p=0.5),
    RandomScale(scale=[0.9, 1.1]),
    RandomFlip(p=0.5),
    RandomJitter(sigma=0.005, clip=0.02),
    GridSample(grid_size=0.05, hash_type="fnv", mode="train", return_grid_coord=True),
    FilterIgnoredBoxes(),
    HistogramEqualization(lower_cutoff=(0.00, 0.05), upper_cutoff=(0.95, 0.97)),
    ToTensor()
]

waymo_det_train_dataset = WaymoDataset(root_dir=_dataset_path, split="train", metadata=WAYMO_DETECTION_METADATA, augmentations=_augs)

if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    sample = waymo_det_train_dataset[0]
    print(f"Dataset length: {len(waymo_det_train_dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", waymo_det_train_dataset.metadata.labels.names)

    PointCloudViewer(
        sample["xyz"].to("cpu").numpy(),
        intensity=sample["intensity"].to("cpu").numpy(), 
        box=sample["box"].to("cpu").numpy(),
        label_names=waymo_det_train_dataset.metadata.labels.names)