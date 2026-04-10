from pathlib import Path
from UniMD3D.datasets.individual.modelnet.dataset import ModelNetDataset
from UniMD3D.datasets.augmentations.augments import *
from UniMD3D.config.conditional_print import conditional_print

conditional_print("Loading ModelNet...")

_dataset_path = Path(__file__).resolve().parent.parent.parent.parent.parent / "data" / "modelnet"

_augs = [
    NormalizeCoord(),
    RandomRotate(angle_ranges=[('z', (-1.0, 1.0)), ("x", (-1/64.0, 1/64.0)), ("y", (-1/64.0, 1/64.0))], p=0.5),
    RandomScale(scale=[0.7, 1.5], anisotropic=True),
    RandomShift(shift=((-0.2, 0.2), (-0.2, 0.2), (-0.2, 0.2))),
    GridSample(grid_size=0.01, hash_type="fnv", mode="train", return_grid_coord=True),
    ShufflePoint(),
    ToTensor()
]

_val_augs = [
    NormalizeCoord(),
    GridSample(grid_size=0.01, hash_type="fnv", mode="train", return_grid_coord=True),
    ToTensor()
]

modelnet_train_dataset = ModelNetDataset(root_dir=_dataset_path, split="train", augmentations=_augs)
modelnet_val_dataset = ModelNetDataset(root_dir=_dataset_path, split="test", augmentations=_val_augs)

if __name__ == "__main__":
    from UniMD3D.tools.misc.visualize import PointCloudViewer
    sample = modelnet_train_dataset[0]

    print(f"Dataset length: {len(modelnet_train_dataset)}")
    print(f"Sample contains: {sample.keys()}")
    print(f"XYZ shape: {sample['xyz'].shape}")
    print("classes: ", modelnet_train_dataset.metadata.labels.names)
    
    labels = sample["dataset_metadata"].labels.to_internal_idx(sample["label"])
    PointCloudViewer(
        sample["xyz"].to("cpu").numpy(), 
        normal=sample["normal"].to("cpu").numpy(), 
        label=labels.to("cpu").numpy(), 
        label_names=modelnet_train_dataset.metadata.labels.names)