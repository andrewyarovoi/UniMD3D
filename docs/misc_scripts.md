# Miscellaneous Scripts Documentation

This document provides detailed usage guidelines for the various utility and helper scripts located in the `tools/misc/` directory.

*Note: All examples below assume you are running in a WSL environment from the root directory of the project, with the required conda environment activated (`conda activate unimd3d`).*

## Standalone Executables

### `debug_train.py`
A wrapper around the standard training pipeline that sets special environment variables and flags to help debug CUDA anomalies or other low-level PyTorch errors. It enforces `CUDA_LAUNCH_BLOCKING=1`, `TORCH_USE_CUDA_DSA=1`, and enables PyTorch anomaly detection (`torch.autograd.set_detect_anomaly(True)`). This is extremely useful when your training crashes with unhelpful asynchronous CUDA errors.

**Usage:**
```bash
python tools/misc/debug_train.py <config_path> [--checkpoint <CHECKPOINT>]
```

**Arguments:**
- `config_path`: (Required) Path to the configuration file (e.g., `configs/my_model_config.py`).
- `--checkpoint CHECKPOINT`: (Optional) Path to a checkpoint from which to resume debugging. (Default: `None`)

**Example:**
Run a buggy configuration to isolate a CUDA index error:
```bash
python tools/misc/debug_train.py configs/experiments/individual/scannet/framework+ptv3.py
```

### `merge_tblogs.py`
A script to sequentially merge multiple TensorBoard log directories into a new unified log. This is particularly useful when a training run is resumed from a checkpoint, resulting in multiple separate TensorBoard log directories that overlap in steps. The run that appears *later* in the list prioritizes over earlier runs if steps overlap.

**Usage:**
```bash
python tools/misc/merge_tblogs.py --out <OUT> [--root <ROOT>] [<directories> ...]
```

**Arguments:**
- `--out OUT`: (Required) Path where the merged event file will be saved.
- `--root ROOT`: (Optional) Base directory to search for 'tb_logs' subdirectories if no specific `directories` are provided.
- `directories`: (Optional) Specific paths to run directories to merge (later ones overwrite earlier ones).

**Examples:**
Merge automatically found `tb_logs` within a root experiment folder:
```bash
python tools/misc/merge_tblogs.py --root results/my_experiment --out results/my_experiment/merged_logs
```
Merge specific separate runs with explicit priority:
```bash
python tools/misc/merge_tblogs.py --out results/merged_logs results/run1 results/run2
```

### `visualize_model_output.py`
Runs a forward pass on a validation dataset and interactively visualizes the Ground Truth vs Predicted 3D point cloud outputs using a PyVista viewer (`PointCloudViewer`).

**Usage:**
```bash
python tools/misc/visualize_model_output.py <config_path> --checkpoint <CHECKPOINT>
```

**Arguments:**
- `config_path`: (Required) Path to the configuration file.
- `--checkpoint CHECKPOINT`: (Required) Path to the trained model `.pth` checkpoint.

**Example:**
```bash
python tools/misc/visualize_model_output.py configs/experiments/individual/scannet/framework+ptv3.py \
    --checkpoint results/my_experiment/checkpoint_best.pth
```
(A PyVista UI window will pop up showing the points, allowing you to cycle through labels, colors, bounds, and normals via keyboard shortcuts).

---

## Utility Modules

The following files are Python modules designed to be imported by other scripts, rather than run directly from the command line:

### `distributed_tracker.py`
Contains the `DistributedTracker` class for safely tracking and synchronizing statistics (like losses or dataset-specific metrics) across distributed GPUs via `torch.distributed.all_gather_object` during training or evaluation.

**Usage Snippet:**
```python
from UniMD3D.tools.misc.distributed_tracker import DistributedTracker

# 1. Initialize tracker (pass True if running with DDP)
tracker = DistributedTracker(distributed=True)

for batch in dataloader:
    # 2. Add local scalars/tensors during the forward pass
    tracker.addScalar("scannet", "loss", 1.25)
    tracker.addTensor("waymo", "iou_intersection", torch.tensor([100, 50, 20]))

# 3. CRITICAL: Synchronize across all ranks BEFORE reading. 
# Must be called simultaneously by all GPU processes to prevent deadlocks.
tracker.reduce()

# 4. Read the globally averaged or summed stats (Rank 0 only typically logs this)
if rank == 0:
    scannet_loss = tracker.getMean("scannet", "loss")
    waymo_total_inter = tracker.getSum("waymo", "iou_intersection")
    print(f"Scannet Loss: {scannet_loss}")
```

### `chunk_data.py`
Provides GPU-accelerated utility functions (`chunk_pointcloud`, `chunk_sample`) for splitting massive point clouds into smaller, overlapping chunks (e.g., 5x5 overlapping voxel areas). It employs dynamic GPU memory checks and shifts to CPU fallback if the cloud is too large.

**Usage Snippet:**
```python
import numpy as np
from UniMD3D.tools.misc.chunk_data import chunk_pointcloud

# Assume we have a massive point cloud dictionary
points = np.random.rand(1000000, 3) 

# Create chunks of approximately 20,000 points each
# Returns a list of tuples: (indices_into_original_cloud, boolean_core_mask)
chunks = chunk_pointcloud(points, chunk_size=20000)

for indices, core_mask in chunks:
    sub_cloud = points[indices]
    
    # Process 'sub_cloud' ...
    
    # The 'core_mask' is used later to discard predictions made in overlapping 
    # border regions, ensuring seamless reassembly without edge-artifacts.
```

### `visualize.py`
Provides the `PointCloudViewer` class, which wraps `pyvista` for interactive 3D point cloud visualization. It supports displaying intensities, velocities, RGB colors, bounding boxes, ground truth labels, predicted labels, instance masks, and normals. Custom keyboard controls are registered automatically.

**Usage Snippet:**
```python
import numpy as np
from UniMD3D.tools.misc.visualize import PointCloudViewer

xyz = np.random.rand(1000, 3)
colors = np.random.randint(0, 255, (1000, 3))
labels = np.random.randint(0, 10, (1000, 1))
label_names = ["wall", "floor", "chair", "table", "door", "window", "bookshelf", "picture", "counter", "desk"]

# Opens an interactive window with standard instructions
viewer = PointCloudViewer(
    xyz=xyz,
    color=colors,
    label=labels,
    label_names=label_names
)
# Inside the viewer:
# Press 'C' to view colors
# Press 'L' to view colored labels
# Click on a point to print its XYZ and Label details to the screen
# Press 'Q' to quit
```
