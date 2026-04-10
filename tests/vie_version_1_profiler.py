import torch
import copy
import warnings
import statistics
from UniMD3D.models.framework.vie.version1 import VariedInputEncoder
from UniMD3D.config.datasets.in_domain.debug.debug import dataloader, mixed_dataset

def run_benchmark():
    # 1. Get a single sample for benchmarking
    print("Fetching single sample from dataloader...")
    # Fetch one batch from cpu dataloader
    cpu_batch = next(iter(dataloader))
    num_points = cpu_batch['xyz'].shape[0]
    print(f"Number of points in batch: {num_points}")
    
    # 2. Define Benchmark parameters
    use_transformers = [True, False]
    chunk_sizes = [32768, None]
    compiles = [True, False]
    
    # Combinations for Fast/Autocast:
    # 1. Baseline: Slow Attention, No Autocast
    # 2. Fast Attention, No Autocast
    # 3. Slow Attention, With Autocast (fp16)
    # 4. Fast Attention, With Autocast (fp16)
    fast_configs = [
        (False, False), # (use_fast, use_autocast)
        (True, False),
        (False, True),
        (True, True)
    ]

    print("\n" + "="*130)
    # Updated header to include Total time
    print(f"{'Fast':<6} {'Auto':<6} {'Tx':<6} {'Chunk':<8} {'Comp':<6} | {'Fwd (ms)':<10} {'Bwd (ms)':<10} {'Total (ms)':<10} {'Mem (MB)':<10}")
    print("="*130)

    # Suppress warnings for cleaner output during loops (e.g. SDPA warnings or Compile warnings)
    warnings.filterwarnings("ignore")

    for ut in use_transformers:
        for cs in chunk_sizes:
            for comp in compiles:
                for use_fast, use_autocast in fast_configs:
                    
                    try:
                        model = VariedInputEncoder(
                            field_dims=mixed_dataset.field_dims,
                            model_dim=32,
                            output_dim=64,
                            num_heads=4,
                            dropout=0.0,
                            add_depth=False,
                            use_fast=use_fast,
                            use_transformer=ut,
                            chunk_size=cs
                        ).cuda()
                    except Exception as e:
                        print(f"{str(use_fast):<6} {str(use_autocast):<6} {str(ut):<6} {str(cs):<8} {str(comp):<6} | Init Failed: {e}")
                        continue

                    if comp:
                        model = torch.compile(model)

                    # --- Prepare Batch ---
                    batch = copy.deepcopy(cpu_batch)
                    for k, v in batch.items():
                        if isinstance(v, torch.Tensor):
                            batch[k] = v.cuda()

                    # --- Warmup ---
                    warmup_iters = 5 if comp else 3
                    try:
                        for _ in range(warmup_iters):
                            model.zero_grad(set_to_none=True)
                            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_autocast):
                                out_batch = model(batch)
                            loss = out_batch['features'].sum()
                            loss.backward()
                    except Exception as e:
                        # Skip this config if it fails (e.g. Flash Attn incompatibility)
                        continue

                    # --- Measurement Loop (5 runs) ---
                    fwd_times = []
                    bwd_times = []
                    mem_usages = []
                    
                    try:
                        for _ in range(5):
                            torch.cuda.synchronize()
                            torch.cuda.reset_peak_memory_stats()
                            
                            start_fwd = torch.cuda.Event(enable_timing=True)
                            end_fwd = torch.cuda.Event(enable_timing=True)
                            start_bwd = torch.cuda.Event(enable_timing=True)
                            end_bwd = torch.cuda.Event(enable_timing=True)

                            model.zero_grad(set_to_none=True)

                            # Bench Forward
                            start_fwd.record()
                            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_autocast):
                                out_batch = model(batch)
                            end_fwd.record()

                            loss = out_batch['features'].sum()

                            # Bench Backward
                            start_bwd.record()
                            loss.backward()
                            end_bwd.record()

                            torch.cuda.synchronize()

                            fwd_times.append(start_fwd.elapsed_time(end_fwd))
                            bwd_times.append(start_bwd.elapsed_time(end_bwd))
                            mem_usages.append(torch.cuda.max_memory_allocated() / (1024 ** 2))

                        # --- Calculate Averages ---
                        avg_fwd = statistics.mean(fwd_times)
                        avg_bwd = statistics.mean(bwd_times)
                        # Calculate total time
                        avg_total = avg_fwd + avg_bwd
                        max_mem = max(mem_usages)

                        # --- Print Result ---
                        chunk_str = str(cs) if cs is not None else "None"
                        # Added avg_total to the print statement
                        print(f"{str(use_fast):<6} {str(use_autocast):<6} {str(ut):<6} {chunk_str:<8} {str(comp):<6} | {avg_fwd:<10.4f} {avg_bwd:<10.4f} {avg_total:<10.4f} {max_mem:<10.2f}")

                    except Exception as e:
                         print(f"{str(use_fast):<6} {str(use_autocast):<6} {str(ut):<6} {str(cs):<8} {str(comp):<6} | Runtime Error: {e}")

                    # Cleanup
                    del model
                    torch.cuda.empty_cache()

if __name__ == "__main__":
    run_benchmark()