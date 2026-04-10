import torch
import torch.distributed as dist
from collections import defaultdict

def _create_stats_entry():
    return {'sum': None, 'count': 0}

def _create_namespace_stats():
    return defaultdict(_create_stats_entry)

class DistributedTracker:
    """
    A class to track and synchronize statistics (scalars and tensors) across distributed GPUs.

    Usage:
        1. Initialize: tracker = DistributedTracker(distributed=True)
        2. Track: tracker.addScalar(namespace, field, value) or tracker.addTensor(namespace, field, tensor)
        3. Synchronize: tracker.reduce()  <-- MUST BE CALLED BY ALL RANKS
        4. Read: val = tracker.getMean(namespace, field)

    WARNING:
        The `reduce()` method involves a collective communication operation (all_gather).
        It MUST be called by ALL ranks simultaneously. Do not place `reduce()` inside
        an `if rank == 0:` block, or your program will hang (deadlock).
    """
    def __init__(self, distributed=False):
        """
        Args:
            distributed (bool): Whether distributed training is enabled.
        """
        self.distributed = distributed
        # Storage: stats[namespace][field] = {'sum': None, 'count': 0}
        self.stats = defaultdict(_create_namespace_stats)
        # Cache for global stats after synchronization
        self.global_stats = None

    def addScalar(self, namespace, field_name, val):
        """
        Adds a scalar value to the local tracker.
        
        Args:
            namespace (str): The dataset or category name (e.g., "semantic_kitti").
            field_name (str): The metric name (e.g., "loss", "accuracy").
            val (float/Tensor): The value to add.
        """
        if torch.is_tensor(val):
            val = val.detach().cpu().item()
            
        entry = self.stats[namespace][field_name]
        if entry['sum'] is None:
            entry['sum'] = 0.0
            
        entry['sum'] += val
        entry['count'] += 1

    def addTensor(self, namespace, field_name, val):
        """
        Adds a tensor value. 
        Assumption: Tensors for the same (namespace, field) always have the same shape.
        
        Args:
            namespace (str): The dataset or category name (e.g., "semantic_kitti").
            field_name (str): The metric name (e.g., "loss", "accuracy").
            val (Tensor): The value to add.
        """
        val = val.detach().cpu()
        
        entry = self.stats[namespace][field_name]
        if entry['sum'] is None:
            entry['sum'] = torch.zeros_like(val)
            
        entry['sum'] += val
        entry['count'] += 1

    def reduce(self):
        """
        Synchronizes stats from all GPUs once and caches the result.
        Call this BEFORE calling getMean/getSum if you plan to access multiple fields.
        """
        if not self.distributed:
            self.global_stats = self.stats
            return

        local_stats = dict(self.stats)
        world_size = dist.get_world_size()
        gathered_stats = [None for _ in range(world_size)]
        
        # Synchronize across ranks
        dist.all_gather_object(gathered_stats, local_stats)

        merged_stats = defaultdict(_create_namespace_stats)
        
        for rank_stats in gathered_stats:
            for ns, fields in rank_stats.items():
                for field, data in fields.items():
                    target = merged_stats[ns][field]
                    
                    if target['sum'] is None:
                        if torch.is_tensor(data['sum']):
                            target['sum'] = data['sum'].clone()
                        else:
                            target['sum'] = data['sum']
                    else:
                        target['sum'] += data['sum']
                        
                    target['count'] += data['count']
        
        self.global_stats = merged_stats
    
    def _check_synced(self):
        """Ensures reduce() has been called before accessing data."""
        if self.global_stats is None:
            raise RuntimeError(
                "Global stats are not synchronized. You must call `tracker.reduce()` "
                "on ALL ranks before calling getters."
            )
        
    def getNamespaces(self):
        """
        Returns a sorted list of all unique namespaces currently tracked.
        Example: ['kitti', 'scannet', 'waymo']
        """
        self._check_synced()
        return sorted(list(self.global_stats.keys()))

    def getFields(self):
        """
        Returns a sorted list of all (namespace, field_name) tuples currently tracked.
        Example: [('kitti', 'loss'), ('kitti', 'acc'), ('scannet', 'loss')]
        """
        self._check_synced()
        fields = []
        for ns, data in self.global_stats.items():
            for field in data.keys():
                fields.append((ns, field))
        return sorted(fields)
    
    def getSum(self, namespace, field_name):
        """
        Returns the total sum for a field across all GPUs.
        - If field is scalar: returns float sum.
        - If field is tensor: returns element-wise sum (Tensor).
        """
        self._check_synced()
        global_stats = self.global_stats
        
        if not self.hasField(namespace, field_name):
            return 0.0
            
        data = global_stats[namespace][field_name]
        
        # Return 0.0 or zero-tensor if uninitialized, otherwise return the sum
        if data['sum'] is None:
            return 0.0
        return data['sum']

    def hasField(self, namespace, field_name):
        """
        Returns true if namespace and field_name in global stats.
        """
        self._check_synced()
        global_stats = self.global_stats
        
        return namespace in global_stats and field_name in global_stats[namespace]

    def getMean(self, namespace, field_name):
        """
        Returns the mean for a field.
        - If field is scalar: returns float mean.
        - If field is tensor: returns element-wise mean (Tensor).
        """
        self._check_synced()
        global_stats = self.global_stats
        
        if not self.hasField(namespace, field_name):
            return 0.0
            
        data = global_stats[namespace][field_name]
        if data['count'] == 0:
            return 0.0 if not torch.is_tensor(data['sum']) else torch.zeros_like(data['sum'])
            
        return data['sum'] / data['count']

    def getFieldMean(self, field_name):
        """
        Returns the mean of field means across all namespaces (will raise errors if called for tensor).
        """
        self._check_synced()
        global_stats = self.global_stats
        
        means = []
        for ns in global_stats:
            if field_name in global_stats[ns]:
                data = global_stats[ns][field_name]
                
                if torch.is_tensor(data['sum']):
                    raise ValueError("DistributedTracker.getFieldMean should only be used for scalars")
                    
                if data['count'] > 0:
                    means.append(data['sum'] / data['count'])
        
        if not means:
            return 0.0
        return sum(means) / len(means)

    def getSampleWeightedFieldMean(self, field_name):
        """
        Returns the sample-weighted mean across all namespaces (will raise errors if called for tensor).
        """
        self._check_synced()
        global_stats = self.global_stats
        
        total_sum = 0.0
        total_count = 0
        
        for ns in global_stats:
            if field_name in global_stats[ns]:
                data = global_stats[ns][field_name]
                
                if torch.is_tensor(data['sum']):
                    raise ValueError("DistributedTracker.getSampleWeightedFieldMean should only be used for scalars")
                
                total_sum += data['sum']
                total_count += data['count']
                
        if total_count == 0:
            return 0.0
        return total_sum / total_count

    def reset(self):
        """Resets the internal storage."""
        self.stats = defaultdict(_create_namespace_stats)
        self.global_stats = None