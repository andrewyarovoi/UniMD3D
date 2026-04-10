from pathlib import Path
from UniMD3D.datasets.individual.sensat_urban.dataset import SensatUrbanDataset
from UniMD3D.datasets.augmentations.augments import *
from UniMD3D.config.conditional_print import conditional_print

conditional_print("Loading SensatUrban...")

_dataset_path = Path(__file__).resolve().parent.parent.parent.parent.parent / "data" / "sensat_urban"

_augs = [
    RandomDropout(dropout_ratio=0.2, dropout_application_ratio=0.2),
    RandomRotate(angle_ranges=[('z', (-1.0, 1.0)), ("x", (-1/64.0, 1/64.0)), ("y", (-1/64.0, 1/64.0))], p=0.5),
    RandomScale(scale=[0.9, 1.1]),
    RandomFlip(p=0.5),
    RandomJitter(sigma=0.005, clip=0.02),
    ChromaticAutoContrast(p=0.2, blend_factor=None),
    ChromaticTranslation(p=0.95, ratio=0.05),
    ChromaticJitter(p=0.95, std=0.05),
    GridSample(grid_size=0.05, hash_type="fnv", mode="train", return_grid_coord=True),
    SphereCrop(sample_rate=0.8, mode="random"),
    SphereCrop(point_max=200000, mode="random"),
    CenterShift(apply_z=False),
    NormalizeColor(),
    ToTensor()
]

sensat_urban_train_dataset = SensatUrbanDataset(
    root_dir=_dataset_path, split="train", augmentations=_augs)

if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    sample = sensat_urban_train_dataset[0]

    print(f"Dataset length: {len(sensat_urban_train_dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", sensat_urban_train_dataset.metadata.labels.names)

    labels = sample["dataset_metadata"].labels.to_internal_idx(sample["label"])
    PointCloudViewer(
        sample["xyz"].to("cpu").numpy(),
        color=sample["color"].to("cpu").numpy(),
        label=labels.to("cpu").numpy(), 
        label_names=sensat_urban_train_dataset.metadata.labels.names)