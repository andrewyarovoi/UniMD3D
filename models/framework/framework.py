import torch.nn as nn

class Framework(nn.Module):
    """
    A modular framework for point cloud processing that integrates Varied Input Encoding (VIE),
    a backbone model, and a multi-head task-specific module. This framework supports unified
    training and inference for tasks like classification, segmentation, and detection by
    chaining the components in a sequential pipeline.

    The VIE module handles diverse input fields (e.g., coordinates, colors, normals) and
    produces dense feature representations. The model aligns these features with task-specific
    embeddings, and the head module computes logits, predictions, or losses for the target tasks.
    """

    def __init__(self, vie: nn.Module, model: nn.Module, head: nn.Module):
        """
        Initialize the Framework with the core components.

        Args:
            vie (nn.Module): The Varied Input Encoder (VIE) module, responsible for encoding
                diverse input fields (e.g., XYZ coordinates, RGB colors, semantic labels) into
                unified dense feature vectors suitable for downstream processing.
            model (nn.Module): The backbone model (e.g., Point Transformer) that processes the
                encoded features and aligns them with task-specific label embeddings for
                effective representation learning.
            head (nn.Module): The multi-head module that handles task-specific computations,
                such as classification logits, segmentation predictions, or detection bounding boxes,
                and supports multi-task learning by enabling/disabling heads as needed.
        """
        super().__init__()
        self.vie = vie
        self.model = model
        self.head = head

    def forward(self, batch):
        """
        Perform a complete forward pass through the framework pipeline.

        Processes the input batch sequentially: first through VIE for encoding,
        then the model for feature refinement, and finally the head for task outputs.
        The batch is modified in place with results from each stage.

        Args:
            batch (dict): Raw input batch data, including point clouds and metadata.
                Expected keys depend on the VIE and task configuration.

        Returns:
            dict: The batch dictionary augmented with encoded features, model outputs,
                and task-specific results (e.g., logits for classification/segmentation).
        """
        batch = self.vie(batch)
        batch = self.model(batch)
        batch = self.head(batch)
        return batch

    def predict(self, batch, return_probs=False):
        """
        Perform inference (prediction) on a pre-processed batch.

        Assumes the batch has already been processed through the framework's forward method.
        Runs the head's prediction logic, which includes post-processing like
        non-maximum suppression for detection or argmax for classification.

        Args:
            batch (dict): A pre-processed batch dictionary with features from VIE and model.
            return_probs (bool, optional): If True, returns class probabilities instead
                of discrete predictions (e.g., softmax outputs). Defaults to False.

        Returns:
            dict: The batch dictionary updated with prediction results from the head
                (e.g., 'predictions' keys for active tasks).
        """
        batch = self.head.predict(batch, return_probs)
        return batch

    def loss(self, batch):
        """
        Compute the training loss for a pre-processed batch.

        Assumes the batch has already been processed through the framework's forward method.
        Calls the head's loss computation, which calculates task-specific losses
        (e.g., cross-entropy for classification, IoU for detection) and aggregates them.

        Args:
            batch (dict): A pre-processed batch dictionary with features and ground truth
                labels, ready for loss computation.

        Returns:
            dict: The batch dictionary with computed losses added (e.g., 'loss' key
                containing the total loss tensor).
        """
        batch = self.head.loss(batch)
        return batch

