import torch
import copy
import statistics
import time
from UniMD3D.models.framework.vie.version1 import VariedInputEncoder as VIE_v1
from UniMD3D.models.framework.vie.version2 import VariedInputEncoder as VIE_v2
from UniMD3D.config.datasets.in_domain.debug.debug import dataloader, mixed_dataset

def run_benchmark():
    # 1. Get a single sample for benchmarking
    print("Fetching single sample from dataloader...")
    # Fetch one batch from cpu dataloader
    cpu_batch = next(iter(dataloader))
    num_points = cpu_batch['xyz'].shape[0]
    print(f"Number of points in batch: {num_points}")
    
    # 2. Define Benchmark parameters
    versions = [("v1", VIE_v1), ("v2", VIE_v2)]
    compiles = [False, True]
    
    print("\n" + "="*100)
    print(f"{'Version':<10} {'Comp':<6} | {'Fwd (ms)':<10} {'Bwd (ms)':<10} {'Total (ms)':<10} {'Mem (MB)':<10}")
    print("="*100)

    for ver_name, VIE_Class in versions:
        for comp in compiles:
            try:
                # Instantiate with default settings, only field_dims is required/common
                if ver_name == "v1":
                     model = VIE_Class(
                        field_dims=mixed_dataset.field_dims,
                        # v1 requires explicit model_dim/output_dim/num_heads matching logic or defaults? 
                        # Checking v1 defaults: model_dim=32, output_dim=64, num_heads=4. 
                        # v2 defaults: proj_dim=32, output_dim=64. v2 keys off 'proj_dim'.
                        # We used default args as requested unless signature mismatch forces us.
                        # v1: field_dims, model_dim=32...
                        # v2: field_dims, proj_dim=32...
                        # We will trust defaults.
                    ).cuda()
                else:
                    model = VIE_Class(
                        field_dims=mixed_dataset.field_dims
                    ).cuda()

            except Exception as e:
                print(f"{ver_name:<10} {str(comp):<6} | Init Failed: {e}")
                continue

            if comp:
                # Reset dynamo to avoid contamination across runs? 
                torch._dynamo.reset()
                model = torch.compile(model)

            # --- Prepare Batch ---
            batch = copy.deepcopy(cpu_batch)
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.cuda()

            # --- Warmup ---
            # Increase warmup for compiled models
            warmup_iters = 10 if comp else 5
            try:
                for _ in range(warmup_iters):
                    model.zero_grad(set_to_none=True)
                    # No autocast
                    out_batch = model(batch)
                    loss = out_batch['features'].sum()
                    loss.backward()
            except Exception as e:
                print(f"{ver_name:<10} {str(comp):<6} | Warmup Failed: {e}")
                continue

            # --- Measurement Loop (10 runs for stability) ---
            fwd_times = []
            bwd_times = []
            mem_usages = []
            
            try:
                for _ in range(10):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    
                    start_fwd = torch.cuda.Event(enable_timing=True)
                    end_fwd = torch.cuda.Event(enable_timing=True)
                    start_bwd = torch.cuda.Event(enable_timing=True)
                    end_bwd = torch.cuda.Event(enable_timing=True)

                    model.zero_grad(set_to_none=True)

                    # Bench Forward
                    start_fwd.record()
                    # No Autocast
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
                avg_total = avg_fwd + avg_bwd
                max_mem = max(mem_usages)

                # --- Print Result ---
                print(f"{ver_name:<10} {str(comp):<6} | {avg_fwd:<10.4f} {avg_bwd:<10.4f} {avg_total:<10.4f} {max_mem:<10.2f}")

            except Exception as e:
                 print(f"{ver_name:<10} {str(comp):<6} | Runtime Error: {e}")

            # Cleanup
            del model
            torch.cuda.empty_cache()

if __name__ == "__main__":
    run_benchmark()
