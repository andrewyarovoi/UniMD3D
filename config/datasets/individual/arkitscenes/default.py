from pathlib import Path
from UniMD3D.datasets.individual.arkitscenes.dataset import ARKitScenesDataset
from UniMD3D.datasets.augmentations.augments import *
from UniMD3D.config.conditional_print import conditional_print

conditional_print("Loading ARKitScenes...")

_dataset_path = Path(__file__).resolve().parent.parent.parent.parent.parent / "data" / "arkitscenes"

_augs = [
    CenterShift(apply_z=True),
    RandomDropout(dropout_ratio=0.2, dropout_application_ratio=0.2),
    RandomRotate(angle_ranges=[('z', (-1.0, 1.0))], p=0.5),
    RandomScale(scale=[0.9, 1.1]),
    RandomFlip(p=0.5),
    RandomJitter(sigma=0.005, clip=0.02),
    ChromaticAutoContrast(p=0.2, blend_factor=None),
    ChromaticTranslation(p=0.95, ratio=0.05),
    ChromaticJitter(p=0.95, std=0.05),
    GridSample(grid_size=0.02, hash_type="fnv", mode="train", return_grid_coord=True),
    SphereCrop(sample_rate=0.4, mode="random"),
    SphereCrop(point_max=204800, mode="random"),
    CenterShift(apply_z=False),
    NormalizeColor(),
    FilterBoxesBelowCount(min_count=5),
    FilterIgnoredBoxes(),
    ToTensor()
]

arkit_scenes_train_dataset = ARKitScenesDataset(root_dir=_dataset_path, split="train", augmentations=_augs)

if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    sample = arkit_scenes_train_dataset[0]

    print(f"Dataset length: {len(arkit_scenes_train_dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", arkit_scenes_train_dataset.metadata.labels.names)

    PointCloudViewer(
        sample["xyz"].to("cpu").numpy(),
        color=sample["color"].to("cpu").numpy(), 
        normal=sample["normal"].to("cpu").numpy(), 
        box=sample["box"].to("cpu").numpy(), 
        label_names=arkit_scenes_train_dataset.metadata.labels.names)