# UniMD3D
Framework for Unified Multi-Dataset 3D Semantic Scene Understanding

## Environment Setup
If using a cluster, you may need load the following modules (or most similar):
```bash
module load cuda/12.6.1
module load anaconda3/2023.03
module load gcc
```

Install with conda:
```bash
sudo apt install build-essential
cd UNIMD3D
conda env create -f environment.yaml
conda activate unimd3d
# adjust torch and cuda version as needed
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
```

Build PointOps (if you have issues, see [DEBUG.md](DEBUG.md)):
```bash
export CUDA_HOME=$CONDA_PREFIX
export CPATH=$CONDA_PREFIX/include:$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/targets/x86_64-linux/lib:$LD_LIBRARY_PATH

# May not need depending on amount of available memory 
export MAX_JOBS=2

pip install --no-build-isolation ./libs/pointops2
```

Add UniMD3D as a package:
```bash
cd UniMD3D
pip install -e .
```

## Running a Module
Many files in this repository include a Main Guard (`if __name__ == "__main__":`). This block serves two purposes:
1. Validation: It runs a localized test to ensure the code in that specific file functions correctly.
2. Demonstration: It provides a "quick-start" example of how to initialize and use the classes or functions within that file.

To run, use:
```bash 
python -m UniMD3D.path.to.module
```
For example:
```bash 
python -m UniMD3D.datasets.individual.s3dis.dataset
```

## Running Training

### Single Node, Single GPU
To run training on a single node, single GPU setup, run the following command:
```bash
python UniMD3D/tools/train.py UniMD3D/config/experiments/path/to/config.py
```
or
```bash
torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=1 \
    UniMD3D/tools/train.py \
    UniMD3D/config/experiments/path/to/config.py
```
For example, if you wish to train on Scannet20, you will need to setup ScanNet V2 in the data directory (see [preprocessing/README.md](preprocessing/README.md) for instructions). Then run:
```bash
python UniMD3D/tools/train.py UniMD3D/config/experiments/individual/scannet/framework+ptv3.py
```
or
```bash
torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=1 \
    UniMD3D/tools/train.py \
    UniMD3D/config/experiments/individual/scannet/framework+ptv3.py
```

### Single Node, Multi GPU
To run training on a single node, multi-GPU setup on SLURM, run the following commands:
```bash
GPUS_PER_NODE=${SLURM_GPUS_ON_NODE:-1}
TOTAL_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$(( TOTAL_CPUS_PER_TASK / GPUS_PER_NODE ))

torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=$GPUS_PER_NODE \
    UniMD3D/tools/train.py \
    UniMD3D/config/experiments/path/to/config.py
```

### Multi Node, Multi GPU
To run training on multiple nodes, multi-GPU setup on SLURM, run the following commands:
```bash
# --- Distributed Environment Setup ---
# Get the name of the first node to act as the Rendezvous Master
MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29500

NUM_NODES=$SLURM_JOB_NUM_NODES
GPUS_PER_NODE=${SLURM_GPUS_ON_NODE:-1}
TOTAL_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-24}
export OMP_NUM_THREADS=$(( TOTAL_CPUS_PER_TASK / GPUS_PER_NODE ))

srun --export=ALL --ntasks=$NUM_NODES --ntasks-per-node=1 --cpus-per-task=$TOTAL_CPUS_PER_TASK \
    python -m torch.distributed.run \
    --nnodes=$NUM_NODES \
    --nproc_per_node=$GPUS_PER_NODE \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    UniMD3D/tools/train.py \
    UniMD3D/config/experiments/path/to/config.py
```

Note: If using sbatch, be sure to set `#SBATCH --ntasks-per-node=1`.

## Viewing Tensorboard Results
To view the results of training, run the following command:
```bash
tensorboard --logdir=UniMD3D/results/path/to/logdir
```
For example:
```bash
tensorboard --logdir=UniMD3D/results/cross-domain_combined_framework_ptv3/20260205_202000
```
## Running Evaluation

To evaluate a trained model on a single GPU, use the `eval.py` script located in the `UniMD3D/tools/` directory. The script supports evaluating models for segmentation, detection, and classification.

### Basic Usage

Run the following command, specifying the model's configuration file and the corresponding checkpoint:

```bash
python UniMD3D/tools/eval.py path/to/config.py path/to/checkpoint.pt
```

### Parameters

- `config_path` (positional): Path to the configuration file used during training.
- `checkpoint` (positional): Path to the trained `.pt` model checkpoint.
- `--task` (optional): Specifies the type of task to evaluate. Valid options are `seg` (segmentation), `det` (detection), or `cls` (classification). By default, it evaluates `seg`.
- `--warmup_steps` (optional): The number of initial inference steps to perform before starting to record the average inference time per sample. Default is `10`.
- `--num_cycles` (optional): The number of evaluation cycles (full passes over the dataset) to run. The script will average the final metrics across these cycles. This is useful for getting more stable metrics and measuring average inference times accurately. Default is `1`.

### Example

To evaluate a PointTransformer V3 framework model on SemanticKITTI (for segmentation) over 3 evaluation cycles:

```bash
python UniMD3D/tools/eval.py \
    UniMD3D/config/experiments/individual/semantickitti/framework+ptv3.py \
    UniMD3D/results/semantickitti_framework_ptv3/checkpoint_best.pt \
    --task seg \
    --num_cycles 3
```

Evaluation metrics, including overall and per-class performance (such as mIoU, AP, or Accuracy) as well as average inference times, will be saved as CSV files into a folder ending in `-metrics` next to the provided checkpoint.

## Adding Datasets

See [datasets/README.md](datasets/README.md) for instructions on how to add your own dataset for multi-dataset training.