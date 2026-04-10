import torch
import torch.nn as nn
from typing import Optional
from UniMD3D.datasets.core.metadata import TaskType

class MultiHead(nn.Module):
    """
    Wrapper module that conditionally applies classification, segmentation,
    and detection heads based on the batch task type.

    Each head:
      - Mutates the input batch in place
      - May contribute a weighted loss term
      - Is executed only if enabled and relevant to the current task
    """

    def __init__(
        self,
        classification_head: Optional[nn.Module] = None,
        segmentation_head: Optional[nn.Module] = None,
        detection_head: Optional[nn.Module] = None,
        class_factor: float = 1.0,
        seg_factor: float = 1.0,
        det_factor: float = 1.0,
        enable_class: bool = True,
        enable_seg: bool = True,
        enable_det: bool = True,
    ):
        """
        Args:
            classification_head: Module handling classification tasks.
            segmentation_head: Module handling segmentation tasks.
            detection_head: Module handling detection tasks.
            class_factor: Loss weight for classification.
            seg_factor: Loss weight for segmentation.
            det_factor: Loss weight for detection.
            enable_class: Enable classification head.
            enable_seg: Enable segmentation head.
            enable_det: Enable detection head.
        """
        super().__init__()

        # Registry of task-specific heads and their configuration
        self.heads = nn.ModuleDict({
            "classification": classification_head if enable_class else nn.Identity(),
            "segmentation": segmentation_head if enable_seg else nn.Identity(),
            "detection": detection_head if enable_det else nn.Identity(),
        })
        self.task_cfg = {
            TaskType.CLASSIFICATION: ("classification", class_factor),
            TaskType.SEGMENTATION: ("segmentation", seg_factor),
            TaskType.DETECTION: ("detection", det_factor),
            TaskType.DETECTION_AXIS_ALIGNED: ("detection", det_factor)
        }

    def forward(self, batch: dict) -> dict:
        """
        Run forward passes for all enabled heads matching the batch task type.

        Args:
            batch: Input batch containing a 'dataset_metadata' field.

        Returns:
            The modified batch.
        """
        task_type = batch["dataset_metadata"].task_type
        tasks = task_type if isinstance(task_type, list) else [task_type]

        for task in tasks:
            name, _ = self.task_cfg[task]
            head = self.heads[name]
            batch = head(batch)

        return batch

    def predict(self, batch: dict, return_probs: bool = False) -> dict:
        """
        Run prediction for all enabled heads present in the batch.

        Args:
            batch: Batch containing head-specific prediction inputs.
            return_probs: Whether to return probabilities instead of logits.

        Returns:
            The modified batch.
        """
        task_type = batch["dataset_metadata"].task_type
        tasks = task_type if isinstance(task_type, list) else [task_type]

        for task in tasks:
            name, _ = self.task_cfg[task]
            if name in batch:
                batch = self.heads[name].predict(batch, return_probs)

        return batch

    def loss(self, batch: dict) -> dict:
        """
        Compute and aggregate weighted losses from all enabled heads.

        Args:
            batch: Batch containing head-specific loss inputs.

        Returns:
            The modified batch with a total 'loss' field.
        """
        total_loss = torch.tensor(0.0, device=batch["xyz"].device)

        task_type = batch["dataset_metadata"].task_type
        tasks = task_type if isinstance(task_type, list) else [task_type]

        for task in tasks:
            name, factor = self.task_cfg[task]
            if name in batch:
                batch = self.heads[name].loss(batch)
                total_loss += factor * batch[name]["loss"]

        batch["loss"] = total_loss
        return batch