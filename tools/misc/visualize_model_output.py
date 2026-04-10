import os
import sys
import argparse
import torch
import importlib.util
from pathlib import Path

# Framework Imports
from UniMD3D.datasets.core.collate_fn import collate_fn
from UniMD3D.tools.misc.visualize import PointCloudViewer
from UniMD3D.tools.eval.box import pred_to_gt_format

# Set matmul precision
torch.set_float32_matmul_precision('high')

def to_cuda(batch):
    """
    Recursively moves a batch of data to the CUDA device.
    """
    if isinstance(batch, torch.Tensor):
        return batch.cuda()
    elif isinstance(batch, dict):
        return {k: to_cuda(v) for k, v in batch.items()}
    elif isinstance(batch, list):
        return [to_cuda(v) for v in batch]
    elif isinstance(batch, tuple):
        return tuple(to_cuda(v) for v in batch)
    else:
        return batch

def import_config_from_path(config_path):
    """
    Dynamically imports a Python configuration module from a specific file path.
    """
    sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
    path = Path(config_path).resolve()
    module_name = path.stem

    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def prepare_val_dataloaders(cfg):
    """
    Initializes validation DataLoaders for each dataset provided in the config.
    """
    loaders = []
    if not hasattr(cfg, "val_datasets_and_batch_sizes"):
        return []

    for dataset, batch_size in cfg.val_datasets_and_batch_sizes:
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=cfg.num_workers,
            drop_last=False,
            pin_memory=True
        )
        loaders.append(loader)
        
    return loaders

def visualize_model_output(model, val_loaders):
    """
    Runs evaluation on the validation sets and visualizes predictions.
    """
    model.eval()
    
    with torch.no_grad():
        for loader in val_loaders:
            dataset_name = loader.dataset.metadata.name
            print(f"Visualizing {dataset_name}...")
            
            for i, batch in enumerate(loader):
                # Move batch to device
                batch = to_cuda(batch)
                
                # Forward pass
                batch = model(batch)
                batch = model.predict(batch, return_probs=False)
                
                point_offsets = batch["point_offsets"].cpu().numpy()
                
                xyz = batch.get("xyz", batch.get("coord", None))
                if xyz is not None:
                    xyz = xyz.cpu().numpy()
                    
                color = batch.get("color", None)
                if color is not None:
                    color = color.cpu().numpy()
                    
                normal = batch.get("normal", None)
                if normal is not None:
                    normal = normal.cpu().numpy()
                    
                intensity = batch.get("intensity", None)
                if intensity is not None:
                    intensity = intensity.cpu().numpy()
                    
                labels = batch.get("label", None)
                if labels is not None:
                    labels = labels.cpu().numpy()
                    
                # Predictions
                preds = None
                if "segmentation" in batch and "predictions" in batch["segmentation"]:
                    preds = batch["segmentation"]["predictions"].cpu().numpy()
                elif "detection" in batch and "point_predictions" in batch["detection"]:
                    preds = batch["detection"]["point_predictions"].cpu().numpy()
                    
                # True boxes
                true_boxes = batch.get("box", None)
                true_box_offsets = batch.get("box_offsets", None)
                if true_boxes is not None:
                    true_boxes = true_boxes.cpu().numpy()
                if true_box_offsets is not None:
                    true_box_offsets = true_box_offsets.cpu().numpy()
                    
                # Predicted boxes
                nms_boxes = None
                nms_box_offsets = None
                if "detection" in batch and "nms_boxes" in batch["detection"]:
                    nms_boxes = batch["detection"]["nms_boxes"].cpu().numpy()
                if "detection" in batch and "nms_box_offsets" in batch["detection"]:
                    nms_box_offsets = batch["detection"]["nms_box_offsets"].cpu().numpy()
                    
                class_names = batch['dataset_metadata'].labels.names
                if class_names is not None:
                    # pass a copy because visualize might mutate
                    class_names_copy = list(class_names)
                else:
                    class_names_copy = None

                for b_idx in range(len(point_offsets) - 1):
                    start = point_offsets[b_idx]
                    end = point_offsets[b_idx+1]
                    
                    sample_xyz = xyz[start:end] if xyz is not None else None
                    sample_color = color[start:end] if color is not None else None
                    sample_normal = normal[start:end] if normal is not None else None
                    sample_intensity = intensity[start:end] if intensity is not None else None
                    sample_labels = labels[start:end] if labels is not None else None
                    sample_preds = preds[start:end].reshape(-1, 1) if preds is not None else None
                    
                    sample_true_boxes = None
                    if true_boxes is not None and true_box_offsets is not None:
                        b_start = true_box_offsets[b_idx]
                        b_end = true_box_offsets[b_idx+1]
                        if b_end > b_start:
                            sample_true_boxes = true_boxes[b_start:b_end]

                    sample_pred_boxes = None
                    if nms_boxes is not None and nms_box_offsets is not None:
                        b_start = nms_box_offsets[b_idx]
                        b_end = nms_box_offsets[b_idx+1]
                        if b_end > b_start:
                            sample_pred_boxes = nms_boxes[b_start:b_end]
                            sample_pred_boxes = pred_to_gt_format(sample_pred_boxes)
                            
                    print(f"\n--- Batch {i}, Sample {b_idx} ---")
                    
                    print("Visualizing Ground Truth...")
                    PointCloudViewer(
                        xyz=sample_xyz,
                        intensity=sample_intensity,
                        color=sample_color,
                        normal=sample_normal,
                        label=sample_labels,
                        box=sample_true_boxes,
                        label_names=list(class_names_copy) if class_names_copy else None
                    )
                    
                    print("Visualizing Predictions...")
                    PointCloudViewer(
                        xyz=sample_xyz,
                        intensity=sample_intensity,
                        color=sample_color,
                        normal=sample_normal,
                        predicted_labels=sample_preds,
                        label=sample_labels,
                        box=sample_pred_boxes,
                        label_names=list(class_names_copy) if class_names_copy else None
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize a UniMD3D model's outputs.")
    
    # Require config path and checkpoint
    parser.add_argument("config_path", type=Path, help="Path to the configuration file.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the trained model checkpoint.")
    
    args = parser.parse_args()

    if not args.checkpoint.exists():
        print(f"Error: Checkpoint file not found at {args.checkpoint}")
        sys.exit(1)

    # Load the config
    print(f"Loading config from {args.config_path}...")
    cfg = import_config_from_path(args.config_path)

    # Output directory
    checkpoint_name = args.checkpoint.stem
    
    # Initialize the model
    print("Initializing model...")
    model = cfg.model
    
    # Load Weights
    print(f"Loading weights from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        new_state_dict = {}
        for k, v in state_dict.items():
            new_key = k.replace("_orig_mod.", "")
            new_state_dict[new_key] = v
        
        model.load_state_dict(new_state_dict)
    else:
        model.load_state_dict(checkpoint)
        
    model.cuda()
    
    print("Compiling model...")
    model = torch.compile(model, mode="default", dynamic=True)

    # Prepare DataLoaders
    print("Preparing data loaders...")
    val_loaders = prepare_val_dataloaders(cfg)
    
    # Run Visualization
    print("Starting visualization...")
    visualize_model_output(model, val_loaders)
