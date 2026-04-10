import os
import sys
import torch
from pathlib import Path

# --- SET DEBUGGING ENVIRONMENT VARIABLES ---
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['TORCH_USE_CUDA_DSA'] = '1'

# --- ENABLE ANOMALY DETECTION ---
torch.autograd.set_detect_anomaly(True)

# Add the directory containing train.py to sys.path to allow importing it
current_dir = Path(__file__).resolve().parent
sys.path.append(str(current_dir))

# Import the original training engine
from UniMD3D.tools.train import *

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
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ

    print(f"--- STARTING DEBUG RUN ---")
    print(f"Config: {args.config_path}")
    print(f"CUDA_LAUNCH_BLOCKING: {os.environ.get('CUDA_LAUNCH_BLOCKING')}")
    print(f"TORCH_USE_CUDA_DSA: {os.environ.get('TORCH_USE_CUDA_DSA')}")
    print(f"Anomaly Detection: Enabled")
    print(f"--------------------------")

    # If running in distributed mode, setup rank
    try:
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
    except Exception as e:
        print("\n\n!! EXCEPTION CAUGHT IN DEBUG SCRIPT !!")
        print(e)
        raise e