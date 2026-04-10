# UniMD3D Main Scripts Documentation

This document explains how to use the primary scripts located in `tools/` for training, evaluating, and finetuning UniMD3D models.

*Note: All examples below assume you are running in a WSL environment from the root directory of the project, with the required conda environment activated:*
```bash
conda activate unimd3d
```

---

## Training (`tools/train.py`)

The `train.py` script is used to train a model from scratch or resume training from an existing checkpoint.

**Usage:**
```bash
python tools/train.py <config_path> [--checkpoint <CHECKPOINT>]
```

**Arguments:**
- `config_path`: (Required) Path to the configuration file (e.g., `configs/my_model_config.py`).
- `--checkpoint CHECKPOINT`: (Optional) Path to a `.pth` checkpoint from which to resume training. Contains model, optimizer, scheduler, and scaler states. (Default: `None`)

### Usage Examples

**Single GPU:**
To run training from scratch on a single node and single GPU setup, simply provide the config path:
```bash
python tools/train.py configs/experiments/individual/scannet/framework+ptv3.py
```

To resume training from a local checkpoint (e.g. if the run was interrupted or you want to continue for more epochs):
```bash
python tools/train.py configs/experiments/individual/scannet/framework+ptv3.py \
    --checkpoint results/my_experiment/20260308_120000/checkpoint_best.pth
```

**Single Node, Multi-GPU (Local/Torchrun):**
To run training across multiple GPUs on the same node, use `torchrun` and set `--nproc_per_node` to the number of available GPUs.
```bash
torchrun --nproc_per_node=4 tools/train.py configs/experiments/individual/scannet/framework+ptv3.py
```

**Multi-Node, Multi-GPU (SLURM Cluster):**
If deploying on a cluster via SLURM, setup the distributed environment variables and use `srun` with `torchrun`:
```bash
MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29500

srun --export=ALL --ntasks=$SLURM_JOB_NUM_NODES --ntasks-per-node=1 \
    python -m torch.distributed.run \
    --nnodes=$SLURM_JOB_NUM_NODES \
    --nproc_per_node=$SLURM_GPUS_ON_NODE \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    tools/train.py \
    configs/experiments/individual/scannet/framework+ptv3.py
```

---

## Evaluation (`tools/eval.py`)

The `eval.py` script computes metrics (such as mIoU and Accuracy), times inference speed, and outputs results per dataset and globally to `.csv` logs in a generated `-metrics` folder.

**Usage:**
```bash
python tools/eval.py <config_path> --checkpoint <CHECKPOINT> [--warmup_steps <WARMUP_STEPS>]
```

**Arguments:**
- `config_path`: (Required) Path to the configuration file.
- `--checkpoint CHECKPOINT`: (Required) Path to the trained model checkpoint to evaluate.
- `--warmup_steps WARMUP_STEPS`: (Optional) Number of warmup steps (batches) to exclude from inference timing measurements to ensure accurate benchmarking. (Default: `10`)

### Usage Examples

**Single GPU Evaluation:**
To evaluate a trained model and calculate metrics while discarding the first 20 steps from timing:
```bash
python tools/eval.py configs/experiments/individual/scannet/framework+ptv3.py \
    --checkpoint results/my_experiment/20260308_120000/checkpoint_best.pth \
    --warmup_steps 20
```

---

## Finetuning (`tools/finetune.py`)

The `finetune.py` script initializes finetuning of a pre-trained model on a new dataset. You may select to specify freezing strategies, like freezing the encoder body and training only the decoder. 

**Usage:**
```bash
python tools/finetune.py <config_path> <checkpoint> [--mode {full,head,decoder}] [--reset_unfrozen_weights]
```

**Arguments:**
- `config_path`: (Required) Path to the target task's configuration file.
- `checkpoint`: (Required) Initial pre-trained checkpoint to finetune from.
- `--mode {full,head,decoder}`: (Optional) The freezing strategy mode. (Default: `full`)
    - `full`: Unfreezes and fine-tunes all model weights.
    - `head`: Freezes the encoder/decoder structure and fine-tunes **only** the task-specific heads.
    - `decoder`: Freezes the encoder body, and fine-tunes the decoder alongside the heads.
- `--reset_unfrozen_weights`: (Optional) Flag to randomly re-initialize weights for the **unfrozen portions** of the model (based on the mode) instead of using the pretrained weights. (Default: `False`)

### Usage Examples

**Single GPU Finetuning (Full Model):**
Fine-tune the entire underlying pretrained model onto a new task target parameter space:
```bash
python tools/finetune.py configs/experiments/individual/scannet/finetune_config.py \
    pretrained_models/base_model.pth \
    --mode full
```

**Single GPU Finetuning (Decoder Only):**
Fine-tune only the decoder and reset its weights to learn a structurally new task head approach from scratch, keeping the base encoder frozen:
```bash
python tools/finetune.py configs/experiments/individual/scannet/finetune_config.py \
    pretrained_models/base_model.pth \
    --mode decoder \
    --reset_unfrozen_weights
```

**Single Node, Multi-GPU Finetuning:**
Similar to `train.py`, you can use `torchrun` to split the finetuning workload across local GPUs:
```bash
torchrun --nproc_per_node=4 tools/finetune.py configs/experiments/individual/scannet/finetune_config.py \
    pretrained_models/base_model.pth \
    --mode full
```

---

## Miscellaneous Scripts

For documentation on other miscellaneous scripts and utilities (like debugging, visualization, tracking), please refer to the [Misc Scripts Documentation](misc_scripts.md).
