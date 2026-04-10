from pathlib import Path
from UniMD3D.datasets.individual.scannet.dataset import ScanNetDataset, SCANNET20_AA_METADATA
from UniMD3D.datasets.augmentations.augments import *
from UniMD3D.config.conditional_print import conditional_print

conditional_print("Loading Scannet20...")

_dataset_path = Path(__file__).resolve().parent.parent.parent.parent.parent / "data" / "scannet"

_augs = [
    CenterShift(apply_z=True),
    RandomDropout(dropout_ratio=0.2, dropout_application_ratio=0.2),
    RandomRotate(angle_ranges=[('z', (-1.0, 1.0)), ("x", (-1/64.0, 1/64.0)), ("y", (-1/64.0, 1/64.0))], p=0.5),
    RandomScale(scale=[0.9, 1.1]),
    RandomFlip(p=0.5),
    RandomJitter(sigma=0.005, clip=0.02),
    ChromaticAutoContrast(p=0.2, blend_factor=None),
    ChromaticTranslation(p=0.95, ratio=0.05),
    ChromaticJitter(p=0.95, std=0.05),
    GridSample(grid_size=0.02, hash_type="fnv", mode="train", return_grid_coord=True),
    SphereCrop(point_max=102400, mode="random"),
    CenterShift(apply_z=False),
    NormalizeColor(),
    GenerateBoxes(align_yaw=False, replace_if_exists=True),
    FilterBoxesBelowCount(min_count=1),
    FilterIgnoredBoxes(),
    ToTensor()
]

_val_augs = [
    CenterShift(apply_z=True),
    GridSample(grid_size=0.02, hash_type="fnv", mode="train", return_grid_coord=True, return_inverse=True),
    CenterShift(apply_z=False),
    NormalizeColor(),
    GenerateBoxes(align_yaw=False, replace_if_exists=True),
    FilterBoxesBelowCount(min_count=1),
    FilterIgnoredBoxes(),
    ToTensor()
]

scannet_20_train_dataset = ScanNetDataset(
    root_dir=_dataset_path, split="train", metadata=SCANNET20_AA_METADATA, augmentations=_augs)

scannet_20_val_dataset = ScanNetDataset(
    root_dir=_dataset_path, split="val", metadata=SCANNET20_AA_METADATA, augmentations=_val_augs)

if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    sample = scannet_20_train_dataset[1]

    print(f"Dataset length: {len(scannet_20_train_dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", scannet_20_train_dataset.metadata.labels.names)

    labels = sample["dataset_metadata"].labels.to_internal_idx(sample["label"])
    PointCloudViewer(
        sample["xyz"].to("cpu").numpy(),
        color=sample["color"].to("cpu").numpy(), 
        normal=sample["normal"].to("cpu").numpy(),
        instance=sample["instance"].to("cpu").numpy(), 
        box=sample["box"].to("cpu").numpy() if "box" in sample else None, 
        label=labels.to("cpu").numpy(), 
        label_names=scannet_20_train_dataset.metadata.labels.names)