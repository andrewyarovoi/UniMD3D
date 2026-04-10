import os
import sys
import argparse
import time
import csv
import torch
import numpy as np
import importlib.util
from pathlib import Path
from tqdm import tqdm

# Framework Imports
from UniMD3D.datasets.core.collate_fn import collate_fn
from UniMD3D.tools.eval.seg_metrics import compute_seg_stats, compute_miou, compute_accuracy
from UniMD3D.tools.eval.det_metrics import evaluate_map_3d_axis_aligned, evaluate_map_3d_yaw_rotated
from UniMD3D.tools.eval.class_metrics import compute_class_stats, compute_accuracy as compute_class_accuracy
from UniMD3D.tools.eval.box import gt_to_pred_format

# Set matmul precision
torch.set_float32_matmul_precision('high')

def to_cuda(batch):
    """
    Recursively moves a batch of data to the CUDA device.

    This utility handles nested data structures commonly found in custom collate functions,
    including Dictionaries, Lists, and Tuples. It leaves non-Tensor data types 
    (e.g., strings, integers, or None) unchanged.

    Args:
        batch (Union[torch.Tensor, dict, list, tuple, Any]): The input batch data.

    Returns:
        Union[torch.Tensor, dict, list, tuple, Any]: The same data structure with all 
        contained Tensors moved to CUDA.
    """
    if isinstance(batch, torch.Tensor):
        return batch.cuda(non_blocking=True)
    elif type(batch).__name__ == "DatasetMetadata":
        return batch.to_device("cuda")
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

@torch.no_grad()
def eval_seg(model, val_loaders, output_dir, warmup_steps, num_cycles=1):
    # Store overall metrics for final report
    overall_metrics = []
    
    for loader in val_loaders:
        dataset_name = loader.dataset.metadata.name
        
        cycle_mious = []
        cycle_maccs = []
        cycle_oas = []
        cycle_times = []
        cycle_per_class_ious = []
        cycle_per_class_accs = []
        
        for cycle in range(num_cycles):
            print(f"Evaluating {dataset_name} (Cycle {cycle+1}/{num_cycles})...")
            
            # Metrics accumulators
            total_inter = []
            total_union = []
            total_target = []
            
            # Timing
            inference_times = []
            times_sample_count = 0
            
            pbar = tqdm(loader, desc=f"  - {dataset_name}")
            
            for i, batch in enumerate(pbar):
                # Move batch to device
                batch = to_cuda(batch)
                
                # Inference Time Start
                if i >= warmup_steps:
                    start_time = time.time()
                
                # Forward pass
                batch = model(batch)
                batch = model.predict(batch, return_probs=False)
                
                # Inference Time End
                if i >= warmup_steps:
                    torch.cuda.synchronize() # Ensure GPU is done
                    end_time = time.time()
                    inference_times.append(end_time - start_time)
                    times_sample_count += len(batch['point_counts'])

                if "segmentation" not in batch:
                    print(f"Warning: 'segmentation' key not found in batch for {dataset_name}. Is the model configured for segmentation?")
                    return

                # Compute stats
                predictions = batch["segmentation"]["predictions"]
                targets, ignore_idx = batch["dataset_metadata"].input_to_semantic_idx(batch["label"])
                metadata = batch["dataset_metadata"]
                num_classes = metadata.labels.length if metadata.semantic_filter is None else metadata.semantic_filter.length
                inter, union, t_counts = compute_seg_stats(predictions, targets, num_classes=num_classes, ignore_index=ignore_idx)
                
                total_inter.append(inter)
                total_union.append(union)
                total_target.append(t_counts)
            
            # Aggregate stats
            inter_sum = torch.stack(total_inter).sum(dim=0)
            union_sum = torch.stack(total_union).sum(dim=0)
            target_sum = torch.stack(total_target).sum(dim=0)
            avg_inference_time = sum(inference_times) / times_sample_count if times_sample_count > 0 else 0.0
            
            # Calculate metrics
            miou, per_class_iou = compute_miou(inter_sum, union_sum)
            oa, macc, per_class_acc = compute_accuracy(inter_sum, target_sum)
            
            # Convert to CPU/Numpy for printing/saving
            if isinstance(per_class_iou, torch.Tensor):
                per_class_iou = per_class_iou.cpu().numpy()
            if isinstance(per_class_acc, torch.Tensor):
                per_class_acc = per_class_acc.cpu().numpy()
                
            cycle_mious.append(miou.item() if isinstance(miou, torch.Tensor) else miou)
            cycle_maccs.append(macc.item() if isinstance(macc, torch.Tensor) else macc)
            cycle_oas.append(oa.item() if isinstance(oa, torch.Tensor) else oa)
            cycle_times.append(avg_inference_time)
            cycle_per_class_ious.append(per_class_iou)
            cycle_per_class_accs.append(per_class_acc)

        # Average metrics across cycles
        avg_miou = sum(cycle_mious) / num_cycles
        avg_macc = sum(cycle_maccs) / num_cycles
        avg_oa = sum(cycle_oas) / num_cycles
        avg_time = sum(cycle_times) / num_cycles

        max_miou = max(cycle_mious)
        max_macc = max(cycle_maccs)
        max_oa = max(cycle_oas)
        
        avg_per_class_ious = np.mean(cycle_per_class_ious, axis=0)
        avg_per_class_accs = np.mean(cycle_per_class_accs, axis=0)

        print(f"  - Results for {dataset_name} over {num_cycles} cycles:")
        print(f"    [Average] mIoU: {avg_miou:.4f} | mAcc: {avg_macc:.4f} | OA: {avg_oa:.4f} | Time: {avg_time:.4f}s/sample")
        print(f"    [Max]     mIoU: {max_miou:.4f} | mAcc: {max_macc:.4f} | OA: {max_oa:.4f}")
        
        # Save Per-Class Metrics
        class_names = loader.dataset.metadata.semantic_label_names
        per_class_file = output_dir / f"per_class_metrics.csv"
        with open(per_class_file, mode='w', newline='') as csv_file:
            fieldnames = ['Class Name', 'IoU', 'Accuracy']
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            
            for i, name in enumerate(class_names):
                writer.writerow({
                    'Class Name': name,
                    'IoU': f"{avg_per_class_ious[i]:.4f}",
                    'Accuracy': f"{avg_per_class_accs[i]:.4f}"
                })

        # Collect overall metrics
        overall_metrics.append({
            'Dataset': dataset_name,
            'mIoU': f"{avg_miou:.4f}",
            'mAcc': f"{avg_macc:.4f}",
            'OA': f"{avg_oa:.4f}",
            'Inference Time (s)': f"{avg_time:.4f}"
        })
            
    # Save Overall Metrics
    overall_file = output_dir / "overall_metrics.csv"
    with open(overall_file, mode='w', newline='') as csv_file:
        fieldnames = ['Dataset', 'mIoU', 'mAcc', 'OA', 'Inference Time (s)']
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in overall_metrics:
            writer.writerow(row)
            
        # Calculate combined average if multiple datasets
        if len(overall_metrics) > 1:
            avg_miou = sum(float(x['mIoU']) for x in overall_metrics) / len(overall_metrics)
            avg_macc = sum(float(x['mAcc']) for x in overall_metrics) / len(overall_metrics)
            avg_oa = sum(float(x['OA']) for x in overall_metrics) / len(overall_metrics)
            avg_time = sum(float(x['Inference Time (s)']) for x in overall_metrics) / len(overall_metrics)
            
            combined_row = {
                'Dataset': 'Combined',
                'mIoU': f"{avg_miou:.4f}",
                'mAcc': f"{avg_macc:.4f}",
                'OA': f"{avg_oa:.4f}",
                'Inference Time (s)': f"{avg_time:.4f}"
            }
            writer.writerow(combined_row)
            print(f"  - Combined mIoU: {avg_miou:.4f}")

    print(f"Evaluation complete. Results saved to {output_dir}")

@torch.no_grad()
def eval_cls(model, val_loaders, output_dir, warmup_steps, num_cycles=1):
    # Store overall metrics for final report
    overall_metrics = []
    
    for loader in val_loaders:
        dataset_name = loader.dataset.metadata.name
        
        cycle_maccs = []
        cycle_oas = []
        cycle_times = []
        cycle_per_class_accs = []
        
        for cycle in range(num_cycles):
            print(f"Evaluating {dataset_name} (Cycle {cycle+1}/{num_cycles})...")
            
            # Metrics accumulators
            total_correct = []
            total_target = []
            
            # Timing
            inference_times = []
            times_sample_count = 0
            
            pbar = tqdm(loader, desc=f"  - {dataset_name}")
            
            for i, batch in enumerate(pbar):
                # Move batch to device
                batch = to_cuda(batch)
                
                # Inference Time Start
                if i >= warmup_steps:
                    start_time = time.time()
                
                # Forward pass
                batch = model(batch)
                batch = model.predict(batch, return_probs=False)
                
                # Inference Time End
                if i >= warmup_steps:
                    torch.cuda.synchronize() # Ensure GPU is done
                    end_time = time.time()
                    inference_times.append(end_time - start_time)
                    times_sample_count += len(batch['point_counts'])

                if "classification" not in batch:
                    print(f"Warning: 'classification' key not found in batch for {dataset_name}. Is the model configured for classification?")
                    return

                # Compute stats
                predictions = batch["classification"]["predictions"]
                targets, ignore_idx = batch["dataset_metadata"].input_to_semantic_idx(batch["label"])
                metadata = batch["dataset_metadata"]
                num_classes = metadata.labels.length if metadata.semantic_filter is None else metadata.semantic_filter.length
                correct, t_counts = compute_class_stats(predictions, targets, num_classes=num_classes, ignore_index=ignore_idx)
                
                total_correct.append(correct)
                total_target.append(t_counts)
            
            # Aggregate stats
            correct_sum = torch.stack(total_correct).sum(dim=0)
            target_sum = torch.stack(total_target).sum(dim=0)
            avg_inference_time = sum(inference_times) / times_sample_count if times_sample_count > 0 else 0.0
            
            # Calculate metrics
            oa, macc, per_class_acc = compute_class_accuracy(correct_sum, target_sum)
            
            # Convert to CPU/Numpy for printing/saving
            if isinstance(per_class_acc, torch.Tensor):
                per_class_acc = per_class_acc.cpu().numpy()
                
            cycle_maccs.append(macc.item() if isinstance(macc, torch.Tensor) else macc)
            cycle_oas.append(oa.item() if isinstance(oa, torch.Tensor) else oa)
            cycle_times.append(avg_inference_time)
            cycle_per_class_accs.append(per_class_acc)

        # Average metrics across cycles
        avg_macc = sum(cycle_maccs) / num_cycles
        avg_oa = sum(cycle_oas) / num_cycles
        avg_time = sum(cycle_times) / num_cycles

        max_macc = max(cycle_maccs)
        max_oa = max(cycle_oas)
        
        avg_per_class_accs = np.mean(cycle_per_class_accs, axis=0)

        print(f"  - Results for {dataset_name} over {num_cycles} cycles:")
        print(f"    [Average] mAcc: {avg_macc:.4f} | OA: {avg_oa:.4f} | Time: {avg_time:.4f}s/sample")
        print(f"    [Max]     mAcc: {max_macc:.4f} | OA: {max_oa:.4f}")
        
        # Save Per-Class Metrics
        class_names = loader.dataset.metadata.semantic_label_names
        per_class_file = output_dir / f"per_class_metrics.csv"
        with open(per_class_file, mode='w', newline='') as csv_file:
            fieldnames = ['Class Name', 'Accuracy']
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            
            for i, name in enumerate(class_names):
                writer.writerow({
                    'Class Name': name,
                    'Accuracy': f"{avg_per_class_accs[i]:.4f}"
                })

        # Collect overall metrics
        overall_metrics.append({
            'Dataset': dataset_name,
            'mAcc': f"{avg_macc:.4f}",
            'OA': f"{avg_oa:.4f}",
            'Inference Time (s)': f"{avg_time:.4f}"
        })
            
    # Save Overall Metrics
    overall_file = output_dir / "overall_metrics.csv"
    with open(overall_file, mode='w', newline='') as csv_file:
        fieldnames = ['Dataset', 'mAcc', 'OA', 'Inference Time (s)']
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in overall_metrics:
            writer.writerow(row)
            
        # Calculate combined average if multiple datasets
        if len(overall_metrics) > 1:
            avg_macc = sum(float(x['mAcc']) for x in overall_metrics) / len(overall_metrics)
            avg_oa = sum(float(x['OA']) for x in overall_metrics) / len(overall_metrics)
            avg_time = sum(float(x['Inference Time (s)']) for x in overall_metrics) / len(overall_metrics)
            
            combined_row = {
                'Dataset': 'Combined',
                'mAcc': f"{avg_macc:.4f}",
                'OA': f"{avg_oa:.4f}",
                'Inference Time (s)': f"{avg_time:.4f}"
            }
            writer.writerow(combined_row)

    print(f"Evaluation complete. Results saved to {output_dir}")

def eval_det(model, val_loaders, output_dir, warmup_steps, num_cycles=1):
    # Store overall metrics for final report
    overall_metrics = []
    
    for loader in val_loaders:
        dataset_name = loader.dataset.metadata.name

        cycle_map25s = []
        cycle_map50s = []
        cycle_times = []
        cycle_metric_res = []

        # Calculate metrics
        metric_thresholds = [0.25, 0.5]
        metadata = loader.dataset.metadata
        label2cat = {i: name for i, name in enumerate(metadata.box_label_names)}
        
        for cycle in range(num_cycles):
            print(f"Evaluating {dataset_name} (Cycle {cycle+1}/{num_cycles})...")
            
            # Metrics accumulators
            gt_annos = []
            dt_annos = []
            
            # Timing
            inference_times = []
            times_sample_count = 0
            
            pbar = tqdm(loader, desc=f"  - {dataset_name}")

            for i, batch in enumerate(pbar):
                # Move batch to device
                batch = to_cuda(batch)
                
                # Inference Time Start
                if i >= warmup_steps:
                    start_time = time.time()
                
                # Forward pass
                batch = model(batch)
                batch = model.predict(batch, return_probs=False)
                
                # Inference Time End
                if i >= warmup_steps:
                    torch.cuda.synchronize() # Ensure GPU is done
                    end_time = time.time()
                    inference_times.append(end_time - start_time) 
                    times_sample_count += len(batch['point_counts'])

                if "detection" not in batch:
                    print(f"Warning: 'detection' key not found in batch for {dataset_name}. Is the model configured for detection?")
                    return

                # Get predictions and targets
                nms_boxes = batch["detection"]["nms_boxes"]
                nms_box_offsets = batch["detection"]["nms_box_offsets"]
                target_boxes = gt_to_pred_format(batch["box"])
                target_offsets = batch["box_offsets"]

                t_boxes = target_boxes[:, :7]
                t_labels, _ = batch["dataset_metadata"].input_to_box_idx(target_boxes[:, -2].long())
                p_boxes = nms_boxes[:, :7]
                p_labels = nms_boxes[:, -2]
                p_scores = nms_boxes[:, -1]
                
                assert (len(nms_box_offsets) == len(target_offsets))
                for i in range(len(nms_box_offsets)-1):
                    p_slice = slice(nms_box_offsets[i], nms_box_offsets[i+1])
                    t_slice = slice(target_offsets[i], target_offsets[i+1])

                    # Store ground truth and predicted boxes/labels per frame
                    dt_annos.append({
                        'pred_boxes_3d': p_boxes[p_slice],
                        'pred_labels_3d': p_labels[p_slice],
                        'pred_scores_3d': p_scores[p_slice]
                    })
                    gt_annos.append({
                        'gt_boxes_3d': t_boxes[t_slice],
                        'gt_labels_3d': t_labels[t_slice]
                    })

            avg_inference_time = sum(inference_times) / times_sample_count if times_sample_count > 0 else 0.0

            from UniMD3D.datasets.core.metadata import TaskType
            if TaskType.DETECTION_AXIS_ALIGNED in (metadata.task_type if isinstance(metadata.task_type, list) else [metadata.task_type]):
                metric_res = evaluate_map_3d_axis_aligned(dt_annos, gt_annos, metric_thresholds, label2cat, ap_mode='11points')
            else:
                metric_res = evaluate_map_3d_yaw_rotated(dt_annos, gt_annos, metric_thresholds, label2cat, ap_mode='11points')

            cycle_map25s.append(metric_res.get('mAP_0.25', 0.0))
            cycle_map50s.append(metric_res.get('mAP_0.50', 0.0))
            cycle_times.append(avg_inference_time)
            cycle_metric_res.append(metric_res)

        avg_map25 = sum(cycle_map25s) / num_cycles
        avg_map50 = sum(cycle_map50s) / num_cycles
        avg_time = sum(cycle_times) / num_cycles

        max_map25 = max(cycle_map25s)
        max_map50 = max(cycle_map50s)

        print(f"  - Results for {dataset_name} over {num_cycles} cycles:")
        print(f"    [Average] mAP@0.25: {avg_map25:.4f} | mAP@0.50: {avg_map50:.4f} | Time: {avg_time:.4f}s/sample")
        print(f"    [Max]     mAP@0.25: {max_map25:.4f} | mAP@0.50: {max_map50:.4f}")
        
        # Save Per-Class Metrics
        per_class_file = output_dir / f"per_class_metrics.csv"
        with open(per_class_file, mode='w', newline='') as csv_file:
            fieldnames = ['Class Name', 'AP_0.25', 'AP_0.50']
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            
            for i, name in enumerate(metadata.box_label_names):
                avg_class_ap25 = sum(res.get(f'{name}_AP_0.25', 0.0) for res in cycle_metric_res) / num_cycles
                avg_class_ap50 = sum(res.get(f'{name}_AP_0.50', 0.0) for res in cycle_metric_res) / num_cycles
                writer.writerow({
                    'Class Name': name,
                    'AP_0.25': f"{avg_class_ap25:.4f}",
                    'AP_0.50': f"{avg_class_ap50:.4f}"
                })

        # Collect overall metrics
        overall_metrics.append({
            'Dataset': dataset_name,
            'mAP@0.25': f"{avg_map25:.4f}",
            'mAP@0.50': f"{avg_map50:.4f}",
            'Inference Time (s)': f"{avg_time:.4f}"
        })
            
    # Save Overall Metrics
    overall_file = output_dir / "overall_metrics.csv"
    with open(overall_file, mode='w', newline='') as csv_file:
        fieldnames = ['Dataset', 'mAP@0.25', 'mAP@0.50', 'Inference Time (s)']
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in overall_metrics:
            writer.writerow(row)
            
        # Calculate combined average if multiple datasets
        if len(overall_metrics) > 1:
            avg_map25 = sum(float(x['mAP@0.25']) for x in overall_metrics) / len(overall_metrics)
            avg_map50 = sum(float(x['mAP@0.50']) for x in overall_metrics) / len(overall_metrics)
            avg_time = sum(float(x['Inference Time (s)']) for x in overall_metrics) / len(overall_metrics)
            
            combined_row = {
                'Dataset': 'Combined',
                'mAP@0.25': f"{avg_map25:.4f}",
                'mAP@0.50': f"{avg_map50:.4f}",
                'Inference Time (s)': f"{avg_time:.4f}"
            }
            writer.writerow(combined_row)
            print(f"  - Combined mAP@0.25: {avg_map25:.4f} | mAP@0.50: {avg_map50:.4f}")

    print(f"Evaluation complete. Results saved to {output_dir}")

def eval_model(model, val_loaders, output_dir, task="seg", warmup_steps=10, num_cycles=1):
    model.eval()

    # Create output directory if missing    
    os.makedirs(output_dir, exist_ok=True)
    
    if task == "seg":
        print("Evaluating Segmentation:")
        eval_seg(model, val_loaders, output_dir, warmup_steps, num_cycles=num_cycles)
    elif task == "det":
        print("Evaluating Detection:")
        eval_det(model, val_loaders, output_dir, warmup_steps, num_cycles=num_cycles)
    elif task == "cls":
        print("Evaluating Classification:")
        eval_cls(model, val_loaders, output_dir, warmup_steps, num_cycles=num_cycles)
    else:
        raise ValueError(f"Unknown task: {task}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a UniMD3D model.")
    
    # Require config path and checkpoint
    parser.add_argument("config_path", type=Path, help="Path to the configuration file.")
    parser.add_argument("checkpoint", type=Path, help="Path to the trained model checkpoint.")
    parser.add_argument("--task", type=str, default="seg", help="Task to evaluate (seg or det or cls).")
    parser.add_argument("--warmup_steps", type=int, default=10, help="Number of warmup steps to exclude from timing.")
    parser.add_argument("--num_cycles", type=int, default=1, help="Number of evaluation cycles to average over.")
    
    args = parser.parse_args()

    if not args.checkpoint.exists():
        print(f"Error: Checkpoint file not found at {args.checkpoint}")
        sys.exit(1)

    # Load the config
    print(f"Loading config from {args.config_path}...")
    cfg = import_config_from_path(args.config_path)

    # Output directory
    checkpoint_name = args.checkpoint.stem
    output_dir = args.checkpoint.parent / f"{checkpoint_name}-metrics"
    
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
    
    # print("Compiling model with torch.compile...")
    # model = torch.compile(model, mode="default", dynamic=True)
    val_loaders = prepare_val_dataloaders(cfg)
    
    # Run Evaluation
    eval_model(model, val_loaders, output_dir, task=args.task, warmup_steps=args.warmup_steps, num_cycles=args.num_cycles)
