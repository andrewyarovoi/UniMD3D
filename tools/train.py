# Distributed training
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel
from torch.distributed import init_process_group, destroy_process_group, all_gather_object, get_world_size

# Framework Import
from UniMD3D.datasets.mixed.mixed_dataset import MixedDataset
from UniMD3D.datasets.mixed.batch_sampler import WeightedBatchSampler
from UniMD3D.datasets.mixed.datasets_weighting import get_dataset_weights
from UniMD3D.datasets.core.collate_fn import collate_fn
from UniMD3D.tools.misc.distributed_tracker import DistributedTracker
from UniMD3D.tools.eval.seg_metrics import compute_seg_stats, compute_miou, compute_accuracy
from UniMD3D.tools.eval.class_metrics import compute_class_stats, compute_accuracy as compute_class_accuracy
from UniMD3D.tools.eval.det_metrics import evaluate_map_3d_axis_aligned, evaluate_map_3d_yaw_rotated
from UniMD3D.tools.eval.box import gt_to_pred_format
from UniMD3D.datasets.core.metadata import TaskType

# Other Imports
import os, sys, argparse, shutil, contextlib, subprocess
from tqdm import tqdm
import torch
from datetime import datetime
import importlib.util
from pathlib import Path
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

def get_git_info():
    try:
        cwd = os.path.dirname(__file__)
        branch = subprocess.check_output(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=cwd, stderr=subprocess.DEVNULL).decode('utf-8').strip()
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=cwd, stderr=subprocess.DEVNULL).decode('utf-8').strip()
        return branch, commit
    except Exception:
        return "Unknown", "Unknown"

# Set matmul precision for faster training (disable if not supported by your GPU)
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

def train(cfg, save_dir, distributed, checkpoint_path=None):
    """
    Executes the main training loop for the segmentation model.

    This function orchestrates the entire training process, including:
    1.  Initializing the model and moving it to CUDA.
    2.  Wrapping the model in DistributedDataParallel (DDP) if distributed training is enabled.
    3.  Loading model state from a checkpoint if provided.
    4.  Setting up the Optimizer, Learning Rate Scheduler, and AMP (Automatic Mixed Precision) GradScaler.
    5.  Iterating through epochs and batches, performing forward/backward passes.
    6.  Handling distributed synchronization of gradients and metrics.
    7.  Logging training statistics to TensorBoard using DistributedTracker.
    8.  Running periodic validation and saving checkpoints (regular and best-performing).

    Args:
        cfg (module): The configuration module containing model architecture, optimizer settings, 
                      scheduler settings, and dataset configurations.
        save_dir (Path): The directory path where checkpoints and TensorBoard logs will be saved.
        distributed (bool): A flag indicating whether the training is running in distributed mode.
        checkpoint_path (Path, optional): Path to a .pth file to resume training from. 
                                          Defaults to None.
    """
    if distributed:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank = 0
        local_rank = 0

    # Initialize the model
    model = cfg.model

    # Load Weights & Determine Start Epoch
    resume_checkpoint = None
    start_epoch = 0
    if checkpoint_path and os.path.exists(checkpoint_path):
        if rank == 0:
            print(f"Resuming from checkpoint: {checkpoint_path}")
        resume_checkpoint = torch.load(checkpoint_path, map_location='cpu')

        # Handle default dict format, and fallback to simple weight-only checkpoints if not dict
        if isinstance(resume_checkpoint, dict) and "model_state_dict" in resume_checkpoint:
            state_dict = resume_checkpoint["model_state_dict"]
            # Fix: Remove _orig_mod. prefix added by torch.compile
            new_state_dict = {}
            for k, v in state_dict.items():
                new_key = k.replace("_orig_mod.", "")
                new_state_dict[new_key] = v
            
            model.load_state_dict(new_state_dict)
            start_epoch = resume_checkpoint["epoch"] + 1
        else:
            model.load_state_dict(resume_checkpoint)
    model.cuda()

    # Compile the model for faster training
    if rank == 0:
        print("Compiling model with torch.compile...")
    model = torch.compile(model, mode="default", dynamic=True)

    if distributed:
        # Wrap the model in DDP
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)
    
    # Get training dataloader
    train_dataloader = prepare_train_dataloader(cfg, distributed)
    val_loaders = prepare_val_dataloaders(cfg, distributed)

    # Setup optimizer / scheduler
    EPOCHS = cfg.epoch
    enable_model_amp = getattr(cfg, "enable_model_amp", False)
    scaler = torch.amp.GradScaler('cuda', enabled=enable_model_amp)
    if rank == 0:
        print(f"Mixed Precision Training: {'Enabled' if enable_model_amp else 'Disabled'}")
        print("------------------------------------\n")

    optimizer_settings = cfg.optimizer_config.copy()
    opt_type = optimizer_settings.pop("type")
    optimizer = opt_type(model.parameters(), **optimizer_settings)

    synch_grad_every_n_steps = getattr(cfg, 'synch_grad_every_n_steps', 1) or 1 # How often to synch gradients
    steps_per_epoch = len(train_dataloader) + synch_grad_every_n_steps - 1 // synch_grad_every_n_steps
    scheduler_settings = cfg.scheduler_config.copy()
    sched_type = scheduler_settings.pop("type")
    scheduler = sched_type(
        optimizer, 
        epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch, 
        **scheduler_settings)
    
    # If we are resuming from prior checkpoint, restore prior states
    if resume_checkpoint and isinstance(resume_checkpoint, dict):
        if "optimizer_state_dict" in resume_checkpoint:
            optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in resume_checkpoint:
            scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
        if "scaler_state_dict" in resume_checkpoint and resume_checkpoint["scaler_state_dict"]:
            scaler.load_state_dict(resume_checkpoint["scaler_state_dict"])

    del resume_checkpoint

    tracker = DistributedTracker(distributed)
    eval_interval = cfg.eval_interval   # How often to evaluate (in epochs)

    writer = None
    if rank == 0:
        os.makedirs(save_dir, exist_ok=True)
        
        # Write train info to file
        branch, commit = get_git_info()
        with open(save_dir / "train_info.txt", "w") as f:
            f.write(f"branch: {branch}\n")
            f.write(f"commit: {commit}\n")
            f.write(f"checkpoint: {checkpoint_path}\n")

        writer = SummaryWriter(log_dir=str(save_dir / "tb_logs"))

    best_metric = 0.0

    # Training loop
    for epoch in range(start_epoch,EPOCHS):
        model.train()

        # Set epoch for samplers to ensure proper shuffling in distributed setting
        if hasattr(train_dataloader.batch_sampler, "set_epoch"):
            train_dataloader.batch_sampler.set_epoch(epoch)
        elif hasattr(train_dataloader.sampler, "set_epoch"):
            train_dataloader.sampler.set_epoch(epoch)

        progress_bar = tqdm(
            train_dataloader, 
            desc=f"Epoch {epoch}", 
            disable=(rank != 0)
        )
        num_batches = len(train_dataloader)

        tracker.reset()
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            batch = to_cuda(batch)

            # Determine if this is a synch step
            is_sync_step = (batch_idx + 1) % synch_grad_every_n_steps == 0 or (batch_idx + 1) == num_batches
            # Determine loss function depending on if using distributed
            loss_function = model.module.loss if distributed else model.loss
            # Use no_sync for DDP, otherwise ignore context
            context = model.no_sync() if (distributed and not is_sync_step) else contextlib.nullcontext()

            # Accumulate gradients over multiple steps
            with context:
                # Forward pass and loss computation
                batch = model(batch)
                batch = loss_function(batch)
                loss = batch["loss"] / synch_grad_every_n_steps
                scaler.scale(loss).backward()

                tracker.addScalar(batch["dataset_metadata"].name, "loss", batch["loss"])
                if "segmentation" in batch:
                    for loss_name, loss_val in batch["segmentation"]["component_losses"].items():
                        tracker.addScalar(batch["dataset_metadata"].name, f"segmentation/{loss_name}_loss", loss_val)
                if "detection" in batch:
                    for loss_name, loss_val in batch["detection"]["component_losses"].items():
                        tracker.addScalar(batch["dataset_metadata"].name, f"detection/{loss_name}_loss", loss_val)
                if "classification" in batch:
                    for loss_name, loss_val in batch["classification"]["component_losses"].items():
                        tracker.addScalar(batch["dataset_metadata"].name, f"classification/{loss_name}_loss", loss_val)
            # If synch step, sync across gpus and update weights
            if is_sync_step:
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                
                # Only step scheduler if the scaler didn't skip the optimizer step (i.e. no inf/nan)
                skip_lr_sched = (scale_before > scaler.get_scale())
                if not skip_lr_sched:
                    scheduler.step()

            if rank == 0 and batch_idx % 10 == 0:
                progress_bar.set_postfix(loss=loss.item(), lr=scheduler.get_last_lr()[0])

        # Save checkpoint in case we need to restart
        if rank == 0:
            path = f"{save_dir}/checkpoint_latest.pth"
            print(f"Saving backup checkpoint to: {path}")
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, path)

        # Write loss
        tracker.reduce()
        if rank == 0:
            # Write learning rate
            writer.add_scalar(f"Combined/LearningRate", scheduler.get_last_lr()[0], epoch)

            # Write overall loss
            for dataset_name in tracker.getNamespaces():
                writer.add_scalar(f"{dataset_name}/Loss/Total", tracker.getMean(dataset_name, "loss"), epoch)
            writer.add_scalar(f"Combined/Loss/Total", tracker.getFieldMean("loss"), epoch)

            all_fields = set(f for _, f in tracker.getFields())
            
            # Write segmentation loss
            seg_fields = [f for f in all_fields if f.startswith("segmentation/")]
            for dataset_name in tracker.getNamespaces():
                for field in seg_fields:
                    if tracker.hasField(dataset_name, field):
                        name = field.split('/', 1)[1].replace('_loss', '').replace('_', ' ').title().replace(' ', '')
                        writer.add_scalar(f"{dataset_name}/Loss/Segmentation/{name}", tracker.getMean(dataset_name, field), epoch)
            for field in seg_fields:
                name = field.split('/', 1)[1].replace('_loss', '').replace('_', ' ').title().replace(' ', '')
                writer.add_scalar(f"Combined/Loss/Segmentation/{name}", tracker.getFieldMean(field), epoch)

            # Write detection loss
            det_fields = [f for f in all_fields if f.startswith("detection/")]
            for dataset_name in tracker.getNamespaces():
                for field in det_fields:
                    if tracker.hasField(dataset_name, field):
                        name = field.split('/', 1)[1].replace('_loss', '').replace('_', ' ').title().replace(' ', '')
                        writer.add_scalar(f"{dataset_name}/Loss/Detection/{name}", tracker.getMean(dataset_name, field), epoch)
            for field in det_fields:
                name = field.split('/', 1)[1].replace('_loss', '').replace('_', ' ').title().replace(' ', '')
                writer.add_scalar(f"Combined/Loss/Detection/{name}", tracker.getFieldMean(field), epoch)

            # Write classification loss
            cls_fields = [f for f in all_fields if f.startswith("classification/")]
            for dataset_name in tracker.getNamespaces():
                for field in cls_fields:
                    if tracker.hasField(dataset_name, field):
                        name = field.split('/', 1)[1].replace('_loss', '').replace('_', ' ').title().replace(' ', '')
                        writer.add_scalar(f"{dataset_name}/Loss/Classification/{name}", tracker.getMean(dataset_name, field), epoch)
            for field in cls_fields:
                name = field.split('/', 1)[1].replace('_loss', '').replace('_', ' ').title().replace(' ', '')
                writer.add_scalar(f"Combined/Loss/Classification/{name}", tracker.getFieldMean(field), epoch)

        if epoch % eval_interval == 0 or epoch == EPOCHS - 1:
            if rank == 0:
                path = f"{save_dir}/checkpoint_{epoch}.pth"
                print("\n------------------------------------")
                print(f"Starting Validation for {epoch}")
                print(f"  - Saving checkpoint to: {path}")
                save_checkpoint(model, optimizer, scheduler, scaler, epoch, path)
            
            val_metric = eval(model, val_loaders, distributed, rank, writer, epoch)
            
            if rank == 0 and val_metric > best_metric:
                print(f"  - Found new best metric: {val_metric:.4f} (Previous: {best_metric:.4f}), Saving checkpoint.")
                best_metric = val_metric
                save_checkpoint(model, optimizer, scheduler, scaler, epoch, f"{save_dir}/checkpoint_best.pth")
                print("------------------------------------\n")

def eval(model, val_loaders, distributed, rank, writer, epoch):
    """
    Runs evaluation on the validation sets, computing mIoU and Accuracy metrics.
    
    Args:
        model (torch.nn.Module): The model to evaluate.
        val_loaders (list[DataLoader]): List of validation DataLoaders (one per dataset).
        distributed (bool): Boolean indicating distributed mode.
        rank (int): Current process rank.
        writer (SummaryWriter): TensorBoard writer (only active on rank 0).
        epoch (int): Current epoch number for logging.
        
    Returns:
        float: The mean Intersection-over-Union (mIoU) averaged across all datasets.
    """
    model.eval()
    tracker = DistributedTracker(distributed)

    primary_metric = None
    det_results = {}
    
    with torch.no_grad():
        for loader in val_loaders:
            # Set epoch for samplers (if needed, usually not for validation but just in case)
            if hasattr(loader.batch_sampler, "set_epoch"):
                loader.batch_sampler.set_epoch(epoch)
            elif hasattr(loader.sampler, "set_epoch"):
                loader.sampler.set_epoch(epoch)

            dataset_name = loader.dataset.metadata.name
            det_results[dataset_name] = {"dt": [], "gt": []}
            pbar = tqdm(loader, desc=f"  - {dataset_name}", disable=(rank != 0))
            
            for batch in pbar:
                # Move batch to device
                batch = to_cuda(batch)
                
                loss_function = model.module.loss if distributed else model.loss
                pred_function = model.module.predict if distributed else model.predict

                # Forward pass and loss computation
                batch = model(batch)
                batch = loss_function(batch)
                batch = pred_function(batch, return_probs=False)
                
                # Record loss values (just for logging)
                tracker.addScalar(dataset_name, "loss", batch["loss"])
                if "segmentation" in batch:
                    for loss_name, loss_val in batch["segmentation"]["component_losses"].items():
                        tracker.addScalar(dataset_name, f"segmentation/{loss_name}_loss", loss_val)
                    primary_metric = "seg" if primary_metric is None else primary_metric
                if "detection" in batch:
                    for loss_name, loss_val in batch["detection"]["component_losses"].items():
                        tracker.addScalar(dataset_name, f"detection/{loss_name}_loss", loss_val)
                    primary_metric = "det" if primary_metric is None else primary_metric
                if "classification" in batch:
                    for loss_name, loss_val in batch["classification"]["component_losses"].items():
                        tracker.addScalar(dataset_name, f"classification/{loss_name}_loss", loss_val)
                    primary_metric = "cls" if primary_metric is None else primary_metric

                # Compute primary metric
                if primary_metric == "seg":
                    predictions = batch["segmentation"]["predictions"]
                    targets, ignore_idx = batch["dataset_metadata"].input_to_semantic_idx(batch["label"])

                    num_classes = len(batch["dataset_metadata"].semantic_label_names)
                    inter, union, t_counts = compute_seg_stats(predictions, targets, num_classes=num_classes, ignore_index=ignore_idx)

                    # Add tensors to tracker
                    tracker.addTensor(dataset_name, "inter", inter)
                    tracker.addTensor(dataset_name, "union", union)
                    tracker.addTensor(dataset_name, "t_counts", t_counts)
                elif primary_metric == "det":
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
                    for idx in range(len(nms_box_offsets)-1):
                        p_slice = slice(nms_box_offsets[idx], nms_box_offsets[idx+1])
                        t_slice = slice(target_offsets[idx], target_offsets[idx+1])

                        det_results[dataset_name]["dt"].append({
                            'pred_boxes_3d': p_boxes[p_slice].cpu(),
                            'pred_labels_3d': p_labels[p_slice].cpu(),
                            'pred_scores_3d': p_scores[p_slice].cpu()
                        })
                        det_results[dataset_name]["gt"].append({
                            'gt_boxes_3d': t_boxes[t_slice].cpu(),
                            'gt_labels_3d': t_labels[t_slice].cpu()
                        })
                elif primary_metric == "cls":
                    predictions = batch["classification"]["predictions"]
                    targets, ignore_idx = batch["dataset_metadata"].input_to_semantic_idx(batch["label"])
                    num_classes = batch["dataset_metadata"].labels.length
                    correct, t_counts = compute_class_stats(predictions, targets, num_classes=num_classes, ignore_index=ignore_idx)
                    
                    # Add tensors to tracker
                    tracker.addTensor(dataset_name, "cls_correct", correct)
                    tracker.addTensor(dataset_name, "cls_t_counts", t_counts)
                
    # Synchronize results across processes
    tracker.reduce()
    
    # Synchronize dict results
    if distributed and primary_metric == "det":
        for d_name in det_results:
            world_size = get_world_size()
            dt_gathered = [None for _ in range(world_size)]
            gt_gathered = [None for _ in range(world_size)]
            all_gather_object(dt_gathered, det_results[d_name]["dt"])
            all_gather_object(gt_gathered, det_results[d_name]["gt"])
            det_results[d_name]["dt"] = [item for sublist in dt_gathered for item in sublist]
            det_results[d_name]["gt"] = [item for sublist in gt_gathered for item in sublist]
        
    mean_metric_all = []
    # Process results per dataset
    for loader in val_loaders:
        d_name = loader.dataset.metadata.name

        if primary_metric == "seg":
            # Get summed stats
            inter_sum = tracker.getSum(d_name, "inter")
            union_sum = tracker.getSum(d_name, "union")
            target_sum = tracker.getSum(d_name, "t_counts")
            
            if inter_sum is not None:
                # Calculate metrics using helper functions
                miou, per_class_iou = compute_miou(inter_sum, union_sum)
                oa, macc, per_class_acc = compute_accuracy(inter_sum, target_sum)
                
                mean_metric_all.append(miou)
                
                if rank == 0:
                    print(f"  - {d_name}: mIoU: {miou:.4f} | mAcc: {macc:.4f} | OA: {oa:.4f} | Avg Loss: {tracker.getMean(d_name, 'loss'):.4f}" )
                    writer.add_scalar(f"{d_name}/mIoU", miou, epoch)
                    writer.add_scalar(f"{d_name}/mAcc", macc, epoch)
                    writer.add_scalar(f"{d_name}/OA", oa, epoch)
                    for i in range(len(per_class_iou)):
                        class_names = loader.dataset.metadata.labels.names
                        writer.add_scalar(f"{d_name}/per_class_iou/{class_names[i]}", per_class_iou[i], epoch)
                        writer.add_scalar(f"{d_name}/per_class_acc/{class_names[i]}", per_class_acc[i], epoch)

        elif primary_metric == "det":
            if d_name in det_results and len(det_results[d_name]["dt"]) > 0:
                metadata = loader.dataset.metadata
                label2cat = {i: name for i, name in enumerate(metadata.box_label_names)}
                if TaskType.DETECTION_AXIS_ALIGNED in (metadata.task_type if isinstance(metadata.task_type, list) else [metadata.task_type]):
                    metric_res = evaluate_map_3d_axis_aligned(det_results[d_name]["dt"], det_results[d_name]["gt"], [0.25, 0.5], label2cat, ap_mode='11points', print_results=False)
                else:
                    metric_res = evaluate_map_3d_yaw_rotated(det_results[d_name]["dt"], det_results[d_name]["gt"], [0.25, 0.5], label2cat, ap_mode='11points', print_results=False)
                
                map25 = metric_res.get('mAP_0.25', 0.0)
                map50 = metric_res.get('mAP_0.50', 0.0)
                
                mean_metric_all.append(map50)
                
                if rank == 0:
                    print(f"  - {d_name}: mAP@0.25: {map25:.4f} | mAP@0.50: {map50:.4f} | Avg Loss: {tracker.getMean(d_name, 'loss'):.4f}" )
                    writer.add_scalar(f"{d_name}/mAP_0.25", map25, epoch)
                    writer.add_scalar(f"{d_name}/mAP_0.50", map50, epoch)
                    
                    for label in label2cat.values():
                        class_ap25 = metric_res.get(f'{label}_AP_0.25', 0.0)
                        class_ap50 = metric_res.get(f'{label}_AP_0.50', 0.0)
                        writer.add_scalar(f"{d_name}/per_class_map25/{label}", class_ap25, epoch)
                        writer.add_scalar(f"{d_name}/per_class_map50/{label}", class_ap50, epoch)

        elif primary_metric == "cls":
            # Get summed stats for classification
            cls_correct_sum = tracker.getSum(d_name, "cls_correct")
            cls_target_sum = tracker.getSum(d_name, "cls_t_counts")
            
            if cls_correct_sum is not None:
                oa, macc, per_class_acc = compute_class_accuracy(cls_correct_sum, cls_target_sum)
                
                mean_metric_all.append(oa)
                
                if rank == 0:
                    print(f"  - {d_name}: mAcc: {macc:.4f} | OA: {oa:.4f} | Avg Loss: {tracker.getMean(d_name, 'loss'):.4f}" )
                    writer.add_scalar(f"{d_name}/mAcc", macc, epoch)
                    writer.add_scalar(f"{d_name}/OA", oa, epoch)
                    for i in range(len(per_class_acc)):
                        class_names = loader.dataset.metadata.labels.names
                        writer.add_scalar(f"{d_name}/per_class_acc/{class_names[i]}", per_class_acc[i], epoch)

    if len(mean_metric_all) > 0:
        avg_metric = sum(mean_metric_all) / len(mean_metric_all)
    else:
        avg_metric = 0.0

    if rank == 0:
        if primary_metric == "seg":
            writer.add_scalar("Combined/mIoU", avg_metric, epoch)
            print(f"  - Combined mIoU: {avg_metric:.4f}")
        elif primary_metric == "det":
            writer.add_scalar("Combined/mAP", avg_metric, epoch)
            print(f"  - Combined mAP: {avg_metric:.4f}")
        elif primary_metric == "cls":
            writer.add_scalar("Combined/OA", avg_metric, epoch)
            print(f"  - Combined OA: {avg_metric:.4f}")
         
    return avg_metric

def save_checkpoint(model, optimizer, scheduler, scaler, epoch, filepath):
    """
    Saves the training state to a checkpoint file, handling DDP model unwrapping.

    The checkpoint dictionary includes:
    - 'epoch': Current epoch.
    - 'model_state_dict': The model weights (unwrapped from DDP).
    - 'optimizer_state_dict': Optimizer state.
    - 'scheduler_state_dict': Learning rate scheduler state.
    - 'scaler_state_dict': AMP GradScaler state (if present).

    Args:
        model (torch.nn.Module): The model instance.
        optimizer (torch.optim.Optimizer): The optimizer instance.
        scheduler (torch.optim.lr_scheduler._LRScheduler): The scheduler instance.
        scaler (torch.cuda.amp.GradScaler or None): The AMP scaler instance.
        epoch (int): The current epoch number.
        filepath (str or Path): The destination path for the checkpoint file.
    """
    # Ensure parent directory exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # Unwrap DDP if present
    if hasattr(model, 'module'):
        model_state = model.module.state_dict()
    else:
        model_state = model.state_dict()

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model_state,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'scaler_state_dict': scaler.state_dict() if scaler else None
    }
    
    torch.save(checkpoint, filepath)

def prepare_train_dataloader(cfg, distributed):
    """
    Initializes a training DataLoader for single or multiple datasets.

    Supports distributed and non-distributed environments. For multiple datasets, 
    it wraps them in a MixedDataset and uses a WeightedBatchSampler to manage 
    proportional sampling based on the configuration strategy.

    Args:
        cfg (Config): Configuration object containing:
                      - 'train_datasets_and_batch_sizes': List of (dataset, batch_size) tuples.
                      - 'weighting_strategy': Strategy for mixing datasets.
                      - 'num_workers': Number of dataloader workers.
        distributed (bool): Whether to enable distributed data parallel (DDP) sampling.

    Returns:
        DataLoader: The configured PyTorch DataLoader ready for the training loop.
    """
    datasets, batch_sizes = zip(*cfg.train_datasets_and_batch_sizes)
    # Handle Multi-Dataset Case
    if len(datasets) > 1:
        if distributed:
            rank = int(os.environ["RANK"])
            world_size = int(os.environ["WORLD_SIZE"])
        else:
            rank = 0
            world_size = 1
    
        dataset = MixedDataset(datasets)
        dataset_lengths = [len(ds) for ds in dataset.datasets]
        sampler = WeightedBatchSampler(
            dataset_lengths=dataset_lengths,
            weights = get_dataset_weights(cfg.weighting_strategy, dataset_lengths),
            batch_sizes=batch_sizes,
            rank = rank,
            world_size = world_size,
            seed = getattr(cfg, 'seed', 0) or 0,
            shuffle = getattr(cfg, 'shuffle', True) or True,
            drop_last = getattr(cfg, 'drop_last', True) or True
        )
        
        dataloader = DataLoader(
            dataset,
            batch_sampler=sampler, 
            collate_fn=collate_fn,
            num_workers=cfg.num_workers,
            prefetch_factor=4,
            pin_memory=True
        )
    else:
        # Handle Single-Dataset Case
        if distributed:
            rank = int(os.environ["RANK"])
            world_size = int(os.environ["WORLD_SIZE"])

            dataloader = DataLoader(
                datasets[0],
                batch_size=batch_sizes[0],
                shuffle=False, 
                collate_fn=collate_fn,
                num_workers=cfg.num_workers,
                drop_last=getattr(cfg, 'drop_last', True) or True,
                pin_memory=True,
                prefetch_factor=4,
                sampler=DistributedSampler(datasets[0], shuffle=True)
            )
        else:
            dataloader = DataLoader(
                datasets[0],
                batch_size=batch_sizes[0],
                shuffle = getattr(cfg, 'shuffle', True) or True,
                collate_fn=collate_fn,
                num_workers=cfg.num_workers,
                drop_last=getattr(cfg, 'drop_last', True) or True,
                prefetch_factor=4,
                pin_memory=True
            )
    return dataloader

def prepare_val_dataloaders(cfg, distributed):
    """
    Initializes validation DataLoaders for each dataset provided in the config.
    
    Args:
        cfg (Config): Configuration object containing 'val_datasets_and_batch_sizes'.
        distributed (bool): Whether to enable distributed data parallel (DDP) sampling.
        
    Returns:
        list[DataLoader]: A list of DataLoaders, one for each validation dataset.
    """
    loaders = []
    if not hasattr(cfg, "val_datasets_and_batch_sizes"):
        return []

    for dataset, batch_size in cfg.val_datasets_and_batch_sizes:
        if distributed:
            sampler = DistributedSampler(dataset, shuffle=False)
        else:
            sampler = None
            
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=cfg.num_workers,
            drop_last=False,
            pin_memory=True,
            sampler=sampler
        )
        loaders.append(loader)
        
    return loaders

def import_config_from_path(config_path):
    """
    Dynamically imports a Python configuration module from a specific file path.
    
    Args:
        config_path (str or Path): The file path to the python config file.
    
    Returns:
        module: The imported Python module.
    
    Raises:
        ImportError: If the module cannot be loaded from the given path.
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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # -----Parse arguments-------
    # Require config path
    parser.add_argument("config_path", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional checkpoint to resume training from")
    args = parser.parse_args()

    # Load the config as a python module
    cfg = import_config_from_path(args.config_path)

    # Generate the save path for logging and checkpointing
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = (Path(__file__).resolve().parent.parent / "results" / cfg.experiment_name / timestamp).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    # Copy config to save_dir for future reference
    shutil.copy(args.config_path, save_dir / "config.py")

    # Determine if in distributed mode based on env vars
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1

    # If running in distributed mode, setup rank
    if (distributed):
        rank = int(os.environ["RANK"])
        if (rank == 0):
            print("Running in distributed mode.")

        # Initialize the process group
        init_process_group(backend='nccl')
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

        # Run training
        train(cfg, save_dir, distributed, args.checkpoint)

        # Cleanup
        destroy_process_group()
    else:
        # Run training
        print("Running in single-GPU mode.")
        train(cfg, save_dir, distributed, args.checkpoint)