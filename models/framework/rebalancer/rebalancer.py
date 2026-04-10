import torch
import torch.nn as nn

class SemanticRebalancer(nn.Module):
    """
    Downsamples frequent classes to balance the class distribution during training.
    """
    def __init__(self, max_downsample=0.8, points_to_full_strength=1_000_000_000):
        """
        Initializes the SemanticRebalancer.

        Args:
            max_downsample (float): The maximum probability (0.0 to 1.0) of dropping a point from the most frequent classes.
            points_to_full_strength (int): The frequency count a given class needs to reach before maximum downsampling strength is applied.
        """
        super().__init__()
        self.max_downsample = max_downsample
        self.points_to_full_strength = points_to_full_strength
        
        # Internal map for tracking frequency of each label
        self.label_frequencies = {}
        self.total_points_seen = 0

    @torch.compiler.disable
    def forward(self, batch):
        """
        Processes a batch of point clouds, dynamically updating class frequencies and applying 
        point-wise downsampling masks to frequent classes to balance the class distribution.

        Args:
            batch (dict): A dictionary containing at least the "label" tensor and "dataset_metadata".

        Returns:
            dict: The modified batch dictionary with frequent points in "label" replaced by the dataset's ignore index.
        """
        if not self.training:
            return batch
            
        if not isinstance(batch, dict) or "label" not in batch:
            return batch

        with torch.no_grad():
            labels = batch["label"]
            metadata = batch["dataset_metadata"]
            assert metadata is not None

            sem_labels, ignore_idx = metadata.input_to_semantic_idx(labels)
            valid_mask = sem_labels != ignore_idx
            valid_labels = labels[valid_mask]
            idx_to_name = metadata.labels.input_idx_to_name
            
            if valid_labels.numel() == 0:
                return batch
                
            unique_labels, counts = torch.unique(valid_labels, return_counts=True)
            unique_labels_list = unique_labels.cpu().tolist()
            counts_list = counts.cpu().tolist()

            counts = torch.zeros(unique_labels.max() + 1, dtype=torch.float32, device=labels.device)
            
            # Update frequencies
            for lbl, count in zip(unique_labels_list, counts_list):
                name = idx_to_name[lbl]
                if name not in self.label_frequencies:
                    self.label_frequencies[name] = 0
                self.label_frequencies[name] += count
                self.total_points_seen += count
                counts[lbl] = self.label_frequencies[name]
            
            max_freq = max(self.label_frequencies.values())
            min_freq = min(self.label_frequencies.values())
            
            # Suppression strength is 0 for classes with frequency 0, and 1 for classes with frequency >= points_to_full_strength
            suppression_strength = 0.5 * (1.0 - torch.cos(torch.pi * torch.clamp(counts / self.points_to_full_strength, 0.0, 1.0)))
            # Weight is 0 for classes with frequency min_freq, and close to 1 for classes with frequency max_freq
            weights = torch.sqrt(torch.clamp(counts - min_freq, min=0.0) / max_freq)
            # Suppression probability is close to 0 for labels with low frequency, and closer to 1 for labels with high frequency
            suppression_prob = torch.clamp(weights * suppression_strength, 0.0, self.max_downsample)

            # Randomly drop points based on suppression probability
            ignore_input_idx = metadata.labels.name_to_input_idx["ignored"]
            rand_tensor = torch.rand_like(valid_labels, dtype=torch.float32)
            point_probs = suppression_prob[valid_labels]
            drop_mask = rand_tensor < point_probs
            valid_labels[drop_mask] = ignore_input_idx

            batch["label"][valid_mask] = valid_labels
            
        return batch

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        """
        Custom state_dict hook to cleanly inject standard Python metric aggregates 
        (label frequencies and total points seen) into the PyTorch state dictionary.
        """
        super()._save_to_state_dict(destination, prefix, keep_vars)
        destination[prefix + "label_frequencies"] = self.label_frequencies
        destination[prefix + "total_points_seen"] = self.total_points_seen

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """
        Custom state_dict load hook to extract and restore the standard Python metric aggregates 
        before PyTorch's default tensor-loading validation parses the remaining state.
        """
        if prefix + "label_frequencies" in state_dict:
            self.label_frequencies = state_dict.pop(prefix + "label_frequencies")
        if prefix + "total_points_seen" in state_dict:
            self.total_points_seen = state_dict.pop(prefix + "total_points_seen")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)