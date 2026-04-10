from torch.utils.data import Dataset
import torch
from torch.utils.data.dataloader import default_collate
from collections.abc import Mapping, Sequence
import warnings

def collate_fn(batch, single_copy=["dataset_metadata", "grid_size"]):
    """
    Custom collate function for batching variable-sized 3D point cloud and bounding box samples.
    
    This function processes combinations of PyTorch tensors, lists of strings, and dictionaries
    (Mappings) commonly produced by 3D dataset `__getitem__` methods.
    
    When collapsing a list of dictionaries into a single batched dictionary:
      - Point clouds ('xyz' and other point attributes) are concatenated along the 0-th dimension.
      - Helper counters (`point_counts`) and prefix sum offsets (`point_offsets`) are generated
        to recover which points belong to which original sample.
      - Box labels ('box') inside the dictionary are treated similarly, getting concatenated with 
        their own `box_counts` and `box_offsets`.
      - Instance IDs ('instance' and 'box_instance') are globally offset so that they remain 
        unique across the entire concatenated batch.
      - Specific keys listed in `single_copy` are copied directly from the first sample, 
        assuming they are identical globally across the dataset.

    Args:
        batch (Sequence): The batch of elements to collate.
        single_copy (List[str], optional): List of string keys whose values should just be 
            shallow-copied from the first dict sample (e.g., dataset-wide metadata).
            
    Returns:
        A collated batch structure (e.g. concatenated Tensor, List of strings, or Dict of Tensors).
    """
    if not isinstance(batch, Sequence):
        raise TypeError(f"Type {type(batch)} is not supported.")
    
    if len(batch) == 0:
        raise ValueError("Received an empty batch.")
    
    @torch.no_grad()
    def generate_counts_and_offsets(lengths, prefix, device):
        """Helper to create counts and prefix sum offsets for a variable length batch."""
        counts = torch.as_tensor(lengths, device=device, dtype=torch.long)
        offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        return {
            f"{prefix}_counts": counts,
            f"{prefix}_offsets": offsets,
        }
    
    # Base Case 1: Tensors are explicitly vertically stacked
    if isinstance(batch[0], torch.Tensor):
        return torch.vstack(list(batch))
    
    # Base Case 2: Strings are simply returned as a list
    elif isinstance(batch[0], str):
        return list(batch)
    
    # Base Case 3: The core case where samples are dictionaries mapping attributes to data
    elif isinstance(batch[0], Mapping):
        assert 'xyz' in batch[0], "The key 'xyz' must be present in all mapping samples."
        target_device = batch[0]['xyz'].device

        # Track variable length points in the batch
        out_batch = generate_counts_and_offsets(
            lengths=[sample['xyz'].shape[0] for sample in batch], 
            prefix='point', 
            device=target_device
        )

        # Standardize keys across all dictionaries in the batch
        shared_keys = batch[0].keys()
        if any(sample.keys() != shared_keys for sample in batch[1:]):
            valid_keys = set(batch[0]).intersection(*batch[1:])
            all_keys = {k for sample in batch for k in sample}
            ignored_keys = all_keys - valid_keys
            warnings.warn(f"Batch samples have differing keys. Ignoring: {ignored_keys}")
            shared_keys = valid_keys

        # Collate individual keys mapping
        for key in shared_keys:
            if key in single_copy:
                # Keys that are exactly identical across all samples
                out_batch[key] = batch[0][key]
                
            elif key == "box":
                # Variable length bounding boxes get their own counters, then recursive collation
                out_batch.update(generate_counts_and_offsets(
                    lengths=[sample[key].shape[0] for sample in batch], 
                    prefix='box', 
                    device=target_device
                ))
                out_batch[key] = collate_fn([sample[key] for sample in batch])
                
            else:
                # Default recursive collation for other features (e.g. float arrays, int labels)
                out_batch[key] = collate_fn([sample[key] for sample in batch])

        # Resolve non-unique instance labels across items in the batch
        # We must offset instance integer labels so every instance remains unique globally
        if "instance" in out_batch:
            assert "point_offsets" in out_batch, "Must contain 'point_offsets' to correct 'instance' labels"
            
            p_offsets = out_batch['point_offsets']
            global_instance_offset = 0
            
            # Iterate through each sample bounds using the offsets
            for i in range(len(p_offsets) - 1):
                start, end = p_offsets[i], p_offsets[i+1]
                
                # Fetch instance array for current sample
                instance_array = out_batch['instance'][start:end]
                
                if len(instance_array) > 0:
                    min_val, max_val = instance_array.min().item(), instance_array.max().item()
                    
                    # Shift so that local IDs start dynamically after the previous batch item
                    global_instance_offset -= min_val
                    out_batch['instance'][start:end] += global_instance_offset
                    
                    # Ensure matching bounding boxes IDs are shifted identically
                    if "box_instance" in out_batch:
                        assert "box_offsets" in out_batch, "Must contain 'box_offsets' to correct 'box_instance' labels"
                        b_offsets = out_batch['box_offsets']
                        b_start, b_end = b_offsets[i], b_offsets[i+1]
                        
                        out_batch["box_instance"][b_start:b_end] += global_instance_offset
                    
                    # Ensure the next item is strictly disjoint from all previous
                    global_instance_offset += max_val + 1

        return out_batch
    
    # Fallback to the default collate procedure
    else:
        return default_collate(batch)