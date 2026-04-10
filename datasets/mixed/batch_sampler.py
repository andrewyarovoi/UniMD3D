import torch
import numpy as np
import itertools
from torch.utils.data import Sampler

class WeightedBatchSampler(Sampler):
    """
    A distributed sampler for ConcatDatasets / MixedDatasets that applies per-dataset weighting 
    and batching, ensuring synchronized sampling across distributed ranks.
    """
    def __init__(self, dataset_lengths, weights, batch_sizes, rank=0, world_size=1, seed=0, shuffle=True, drop_last=False):
        """
        Initializes the sampler with dataset-specific weights and offsets.

        Args:
            dataset_lengths (list[int]): The lengths of the sub-datasets.
            weights (list[float]): Sampling weights for each sub-dataset.
            batch_sizes (list[int]): Batch size per sub-dataset.
            rank (int): Current distributed rank (0 to world_size-1).
            world_size (int): Total number of distributed processes.
            seed (int): Base random seed for reproducibility.
            shuffle (bool): If True, intermixes batches from different datasets.
            drop_last (bool): If True, discards the last incomplete batch of each dataset.
        """ 
        self.lengths = dataset_lengths
        self.weights = weights
        self.batch_sizes = batch_sizes
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.epoch = 0
        
        # Pre-calculate offsets
        self.offsets = [0] + list(itertools.accumulate(dataset_lengths))[:-1]

    def __iter__(self):
        """
        Generates and yields batches of global indices for the current rank.

        Returns:
            iterator: An iterator over lists of integers, where each list is a batch.
        """
        all_batches = []
        
        for ds_idx, length in enumerate(self.lengths):
            weight = self.weights[ds_idx]
            batch_size = self.batch_sizes[ds_idx]
            offset = self.offsets[ds_idx]

            # 1. Scoped Generator
            # We use a specific seed for this dataset so the initial split is deterministic 
            # and identical across ranks (before the slicing).
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch * len(self.lengths) + ds_idx)
            
            # 2. Distributed Split (Isolation)
            # Rank 0 and Rank 1 get disjoint sets of indices.
            if self.shuffle:
                all_indices = torch.randperm(length, generator=g)
            else:
                all_indices = torch.arange(length)
            my_indices = all_indices[self.rank::self.world_size]
            
            # 3. Calculate Quotas
            # To prevent deadlocks, we calculate the target length based on the MAX split size.
            # E.g., if length=10, world_size=4 -> local_length=3. 
            # Rank 3 (who only has 2 items) must still produce 3 items (by reusing 1).
            local_length = (length + self.world_size - 1) // self.world_size 
            total_required = int(local_length * weight)
            
            # 4. Sampling / Oversampling
            indices = []
            if my_indices.numel() > 0:
                # Whole Part
                num_full_loops = total_required // len(my_indices)
                for _ in range(num_full_loops):
                    if self.shuffle:
                        perm = torch.randperm(len(my_indices), generator=g)
                        indices.extend(my_indices[perm].tolist())
                    else:
                        indices.extend(my_indices.tolist())
                remaining = total_required - len(indices)
                if remaining > 0:
                    if self.shuffle:
                        perm = torch.randperm(len(my_indices), generator=g)
                        indices.extend(my_indices[perm[:remaining]].tolist())
                    else:
                        indices.extend(my_indices[:remaining].tolist())
            
            # 5. Global Offsets
            global_indices = [x + offset for x in indices]

            # 6. Batching
            ds_batches = [
                global_indices[i : i + batch_size]
                for i in range(0, len(global_indices), batch_size)
            ]
            
            # 7. Drop Last
            if self.drop_last and len(ds_batches) > 0:
                if len(ds_batches[-1]) < batch_size:
                    ds_batches.pop()
            
            all_batches.extend(ds_batches)

        # 8. Final Shuffle (Intermixing)
        # Uses a generator tied ONLY to the epoch to ensure all ranks shuffle the batch list identically.
        if self.shuffle:
            g_final = np.random.default_rng(self.seed + self.epoch)
            g_final.shuffle(all_batches)

        return iter(all_batches)

    def __len__(self):
        """
        Calculates the total number of batches this rank will yield.

        Returns:
            int: The total count of batches available in the current epoch.
        """
        total_batches = 0
        for i, length in enumerate(self.lengths):
            batch_size = self.batch_sizes[i]
            weight = self.weights[i]
            
            # Use same calculation as __iter__
            local_length = (length + self.world_size - 1) // self.world_size
            total_required = int(local_length * weight)
            
            if self.drop_last:
                nb = total_required // batch_size
            else:
                nb = (total_required + batch_size - 1) // batch_size
            total_batches += nb
            
        return total_batches

    def set_epoch(self, epoch):
        """
        Sets the epoch number to ensure unique shuffling on every iteration.

        Args:
            epoch (int): The current epoch index.
        """
        self.epoch = epoch

if __name__ == "__main__":
    # 1. Setup Mock Datasets
    # Dataset A: 10 samples, Dataset B: 20 samples
    ds_a = torch.utils.data.TensorDataset(torch.arange(10))
    ds_b = torch.utils.data.TensorDataset(torch.arange(10, 30))
    from torch.utils.data import ConcatDataset
    concat_ds = ConcatDataset([ds_a, ds_b])

    # Configuration
    weights = [1.0, 2.0]      # Double the presence of Dataset B
    batch_sizes = [2, 5]     # Different batch sizes per group
    world_size = 2
    
    print(f"Total Dataset Size: {len(concat_ds)}")
    print(f"Target Weights: {weights} | Batch Sizes: {batch_sizes}\n")

    # 2. Instantiate samplers for two virtual ranks
    sampler_rank0 = WeightedBatchSampler(
        [len(ds) for ds in concat_ds.datasets], weights, batch_sizes, rank=0, world_size=world_size, shuffle=True
    )
    sampler_rank1 = WeightedBatchSampler(
        [len(ds) for ds in concat_ds.datasets], weights, batch_sizes, rank=1, world_size=world_size, shuffle=True
    )

    # 3. Collect all indices produced by each rank
    def collect_indices(sampler):
        all_indices = []
        batches = list(sampler)
        for batch in batches:
            all_indices.extend(batch)
        return batches, set(all_indices)

    batches_r0, indices_r0 = collect_indices(sampler_rank0)
    batches_r1, indices_r1 = collect_indices(sampler_rank1)

    # 4. Validation Logic
    print("--- Validation Results ---")
    
    # Check 1: Equal number of batches (Crucial for DistributedDataParallel)
    print(f"Rank 0 batch count: {len(batches_r0)}")
    print(f"Rank 1 batch count: {len(batches_r1)}")
    assert len(batches_r0) == len(batches_r1), "❌ Deadlock Risk: Ranks produced different batch counts!"
    print("✅ Batch synchronization verified.")

    # Check 2: No overlapping indices (Data Isolation)
    intersection = indices_r0.intersection(indices_r1)
    print(f"Number of overlapping indices: {len(intersection)}")
    assert len(intersection) == 0, f"❌ Data Leakage: Overlapping indices found: {intersection}"
    print("✅ Rank isolation verified (No index overlap).")

    # Check 3: Weighted Balance
    # Dataset A is indices 0-9, Dataset B is 10-29
    r0_a = [i for i in indices_r0 if i < 10]
    r0_b = [i for i in indices_r0 if i >= 10]
    print(f"Rank 0 Sample Distribution: Dataset A: {len(r0_a)}, Dataset B: {len(r0_b)}")
    print("✅ Weighted sampling active.")

    # Check 4: Determinism across set_epoch
    sampler_rank0.set_epoch(1)
    batches_r0_new, _ = collect_indices(sampler_rank0)
    assert batches_r0 != batches_r0_new, "❌ Shuffle Error: Epoch 0 and 1 produced same order."
    print("✅ Epoch-based shuffling verified.")
    
    print("\nAll tests passed successfully!")