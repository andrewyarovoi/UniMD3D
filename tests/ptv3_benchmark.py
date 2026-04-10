import torch
import copy
import warnings
import statistics
from torch.utils.data import DataLoader
from UniMD3D.models.framework.vie.version1 import VariedInputEncoder
from UniMD3D.models.models.ptv3.ptv3 import PointTransformerV3
from UniMD3D.config.datasets.individual.waymo.default import waymo_train_dataset as train_dataset
from UniMD3D.datasets.core.collate_fn import collate_fn

def run_benchmark():
    # 1. Get a single sample for benchmarking
    print("Fetching single sample from Waymo dataloader...")
    # Use batch_size=2 as per waymo.py config
    loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True, # Random sample
        collate_fn=collate_fn,
        num_workers=4, # Reduced workers for simplified script execution
        pin_memory=True
    )
    
    # Fetch one batch
    try:
        cpu_batch = next(iter(loader))
    except Exception as e:
        print(f"Error fetching batch: {e}")
        return

    num_points = cpu_batch['xyz'].shape[0]
    print(f"Number of points in batch: {num_points}")
    
    # 2. Define Shared/Fixed Parameters (from waymo.py)
    vie_out_dim = 32
    model_out_dim = 64
    
    # Init VIE (Fixed config)
    vie = VariedInputEncoder(
        field_dims=train_dataset.field_dims, 
        model_dim=32,
        output_dim=vie_out_dim, 
        num_heads=4, 
        dropout=0.0,
        add_depth=True,
        use_fast=False,
        use_transformer=False,
        chunk_size=None
    ).cuda()
    
    # Configs to test
    # (use_fast, use_autocast)
    configs = [
        (False, False),
        (True, False),
        (False, True),
        (True, True)
    ]

    print("\n" + "="*100)
    print(f"{'Fast':<6} {'Auto':<6} | {'Fwd (ms)':<10} {'Bwd (ms)':<10} {'Total (ms)':<10} {'Mem (MB)':<10}")
    print("="*100)

    # Suppress warnings
    warnings.filterwarnings("ignore")

    for use_fast, use_autocast in configs:
        try:
            # Init PTV3 with current config
            # (Parameters copied from waymo.py)
            model = PointTransformerV3(
                in_channels=vie_out_dim,
                order=["z", "z-trans", "hilbert", "hilbert-trans"],
                stride=(2, 2, 2, 2),
                enc_depths=(2, 2, 2, 6, 2),
                enc_channels=(vie_out_dim, 64, 128, 256, 512),
                enc_num_head=(2, 4, 8, 16, 32),
                enc_patch_size=(1024, 1024, 1024, 1024, 1024),
                dec_depths=(2, 2, 2, 2),
                dec_channels=(model_out_dim, 64, 128, 256),
                dec_num_head=(4, 4, 8, 16),
                dec_patch_size=(1024, 1024, 1024, 1024),
                mlp_ratio=4,
                qkv_bias=True,
                attn_drop=0.0,
                proj_drop=0.0,
                drop_path=0.3,
                pre_norm=True,
                shuffle_orders=True,
                use_fast=use_fast,
                enc_only_mode=False,
                pdnorm_bn=False,
                pdnorm_ln=False,
            ).cuda()
        except Exception as e:
            print(f"{str(use_fast):<6} {str(use_autocast):<6} | Init Failed: {e}")
            continue

        # --- Warmup ---
        warmup_iters = 3
        try:
            for _ in range(warmup_iters):
                # Prepare batch
                batch = copy.deepcopy(cpu_batch)
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        batch[k] = v.cuda()
                
                # Run VIE (outside measurement)
                with torch.no_grad():
                    # VIE forward might need autocast if we want consistent types? 
                    # Usually VIE is small/embedding, maybe fp32 is fine. 
                    # waymo.py doesn't specify autocast for VIE specifically, usually managed globally by framework.
                    # We'll run it in default precision or matching the target autocast to be realistic?
                    # But the task says "only the PointTransformer section" for measurement.
                    # Let's run VIE in default (fp32) or autocast if enabled, but detach output.
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_autocast):
                        batch = vie(batch)
                
                # Detach features to isolate PTV3 backward
                if 'features' in batch:
                    batch['features'] = batch['features'].detach().requires_grad_(True)
                
                model.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_autocast):
                    out_batch = model(batch)
                loss = out_batch['features'].sum()
                loss.backward()
        except Exception as e:
            # Skip this config if it fails
            print(f"{str(use_fast):<6} {str(use_autocast):<6} | Warmup Failed: {e}")
            continue

        # --- Measurement Loop (5 runs) ---
        fwd_times = []
        bwd_times = []
        mem_usages = []
        
        try:
            for _ in range(5):
                # Reset batch for this run
                batch = copy.deepcopy(cpu_batch)
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        batch[k] = v.cuda()
                
                # Run VIE
                with torch.no_grad():
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_autocast):
                        batch = vie(batch)
                
                if 'features' in batch:
                    batch['features'] = batch['features'].detach().requires_grad_(True)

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
            avg_total = avg_fwd + avg_bwd
            max_mem = max(mem_usages)

            # --- Print Result ---
            print(f"{str(use_fast):<6} {str(use_autocast):<6} | {avg_fwd:<10.4f} {avg_bwd:<10.4f} {avg_total:<10.4f} {max_mem:<10.2f}")

        except Exception as e:
                print(f"{str(use_fast):<6} {str(use_autocast):<6} | Runtime Error: {e}")

        # Cleanup
        del model
        torch.cuda.empty_cache()

if __name__ == "__main__":
    run_benchmark()
