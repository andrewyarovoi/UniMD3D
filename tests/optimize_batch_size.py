
import argparse
import sys
import time
import torch
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from UniMD3D.tools.train import import_config_from_path

def get_memory_usage():
    """Returns the peak GPU memory usage in MB and as a fraction of total memory."""
    if not torch.cuda.is_available():
        return 0, 0.0
    
    device = torch.device("cuda")
    total_memory = torch.cuda.get_device_properties(device).total_memory
    max_memory = torch.cuda.max_memory_allocated(device)
    
    return max_memory / 1024**2, max_memory / total_memory

def benchmark_batch_size(cfg_path, min_bs, max_bs, mem_thresh, warmup, steps):
    print(f"Benchmarking Config: {cfg_path}")
    print(f"Range: [{min_bs}, {max_bs}], Memory Threshold: {mem_thresh*100}%")
    
    try:
        cfg = import_config_from_path(cfg_path)
    except Exception as e:
        print(f"Error loading config: {e}")
        return

    # Extract components
    dataset = cfg.train_dataset
    collate_fn = cfg.collate_fn
    model_orig = cfg.model
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        print("CUDA not available, cannot benchmark memory.")
        return

    best_throughput = 0
    optimal_bs = -1
    
    # We loop through batch sizes
    for bs in range(min_bs, max_bs + 1):
        print(f"\n--- Testing Batch Size: {bs} ---")
        
        # 1. Create DataLoader
        try:
            dataloader = torch.utils.data.DataLoader(
                dataset,
                batch_size=bs,
                shuffle=True,
                collate_fn=collate_fn,
                num_workers=min(4, cfg.num_workers), # Reduce workers to avoid overhead noise
                pin_memory=True,
                drop_last=True
            )
        except Exception as e:
            print(f"Failed to create DataLoader: {e}")
            break

        if len(dataloader) < warmup + steps:
            print(f"Dataset too small for requested steps ({len(dataloader)} batches < {warmup + steps}). Skipping.")
            continue

        # 2. Setup Model (Deep copy to reset states if needed, but simple move to device is usually enough)
        # To be safe against memory leaks, we'll clear cache before starting
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        try:
            # Re-instantiate model if possible or deepcopy? 
            # Model might be large. Let's assume re-using the model instance is okay 
            # if we are just careful about memory. 
            # Actually, to be strictly safe and avoid accumulating gradients, we should re-init.
            # But the config object already instantiated it. 
            # We will just move it to device and train.
            model = model_orig
            model.to(device)
            model.train()
            
            optimizer_cls = cfg.optimizer_config['type']
            optimizer_args = {k:v for k,v in cfg.optimizer.items() if k != 'type'}
            optimizer = optimizer_cls(model.parameters(), **optimizer_args)
            
            use_amp = getattr(cfg, "use_float16", False)
            scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
            
            # 3. Warmup
            print("Warming up...")
            iterator = iter(dataloader)
            for _ in range(warmup):
                batch = next(iterator)
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        batch[k] = v.to(device)
                
                optimizer.zero_grad()
                with torch.autocast(device_type="cuda", enabled=use_amp):
                    batch = model(batch)
                    batch = model.loss(batch)
                    loss = batch["loss"]
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            
            # 4. Measurement
            print("Measuring...")
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start_time = time.time()
            total_samples = 0
            
            for _ in range(steps):
                batch = next(iterator)
                # Count samples
                # Assuming batch['point_counts'] or similar gives batch size, 
                # but 'bs' variable is the intended batch size. 
                # Let's verify actual batch size from data if possible, or just use 'bs'
                current_bs = bs 
                if "point_counts" in batch:
                     current_bs = len(batch["point_counts"])
                
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        batch[k] = v.to(device)
                
                optimizer.zero_grad()
                with torch.autocast(device_type="cuda", enabled=use_amp):
                    batch = model(batch)
                    batch = model.loss(batch)
                    loss = batch["loss"]
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
                total_samples += current_bs

            torch.cuda.synchronize()
            end_time = time.time()
            
            duration = end_time - start_time
            throughput = total_samples / duration
            
            peak_mb, peak_ratio = get_memory_usage()
            
            print(f"Results for BS={bs}:")
            print(f"  Throughput: {throughput:.2f} samples/sec")
            print(f"  Peak Memory: {peak_mb:.2f} MB ({peak_ratio*100:.2f}%)")
            
            if peak_ratio > mem_thresh:
                print(f"!! Memory threshold ({mem_thresh*100}%) exceeded !!")
                break
            
            if throughput > best_throughput:
                best_throughput = throughput
                optimal_bs = bs
                
        except RuntimeError as e:
            error_msg = str(e)
            if "out of memory" in error_msg:
                print(f"!! CUDA Out of Memory with BS={bs} !!")
                torch.cuda.empty_cache()
                break # Stop increasing batch size
            elif "CUBLAS_STATUS_NOT_SUPPORTED" in error_msg:
                 print(f"!! CUDA Error (CUBLAS_STATUS_NOT_SUPPORTED) with BS={bs} - likely tensor size/shape limit !!")
                 torch.cuda.empty_cache()
                 break
            else:
                print(f"RuntimeError detected: {e}")
                print("Treating as fatal for this batch size and stopping search.")
                torch.cuda.empty_cache()
                break
                
        except StopIteration:
            print("Run out of data during measurement.")
            break
        except Exception as e:
             # Catch other unexpected errors
             print(f"Unexpected error with BS={bs}: {e}")
             break
            
    print("\n--- Benchmarking Complete ---")
    if optimal_bs != -1:
        print(f"Optimal Batch Size: {optimal_bs} (Throughput: {best_throughput:.2f} samples/sec)")
    else:
        print("No valid batch size found under memory threshold.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find optimal batch size")
    parser.add_argument("config_path", help="Path to config file", nargs='?', default="config/experiments/individual/waymo.py")
    parser.add_argument("--min_batch_size", type=int, default=1)
    parser.add_argument("--max_batch_size", type=int, default=8) 
    parser.add_argument("--memory_threshold", type=float, default=0.85)
    parser.add_argument("--warmup_steps", type=int, default=5)
    parser.add_argument("--measure_steps", type=int, default=10)
    
    args = parser.parse_args()
    
    benchmark_batch_size(
        args.config_path, 
        args.min_batch_size, 
        args.max_batch_size, 
        args.memory_threshold, 
        args.warmup_steps, 
        args.measure_steps
    )
