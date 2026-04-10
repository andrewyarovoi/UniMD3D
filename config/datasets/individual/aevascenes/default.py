from pathlib import Path
from UniMD3D.datasets.individual.aevascenes.dataset import AevaScenesDataset
from UniMD3D.datasets.augmentations.augments import *
from UniMD3D.config.conditional_print import conditional_print

conditional_print("Loading AevaScenes...")

_dataset_path = Path(__file__).resolve().parent.parent.parent.parent.parent / "data" / "aevascenes"

_augs = [
    RandomRotate(angle_ranges=[('z', (-1.0, 1.0))], p=0.5),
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

_val_augs = [
    GridSample(grid_size=0.05, hash_type="fnv", mode="train", return_grid_coord=True, return_inverse=True),
    FilterBoxesBelowCount(min_count=5),
    FilterIgnoredBoxes(),
    HistogramEqualization(),
    ToTensor()
]

aevascenes_train_dataset = AevaScenesDataset(root_dir=_dataset_path, split="train", augmentations=_augs)
aevascenes_val_dataset = AevaScenesDataset(root_dir=_dataset_path, split="test", augmentations=_val_augs)
