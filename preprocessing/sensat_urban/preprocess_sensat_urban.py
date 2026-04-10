#!/usr/bin/env python3
"""
Recursively convert all .ply files in a directory tree into .npy files,
mirroring the folder structure in a separate 'numpy' output directory.

Example:
    Input:  /some/path/ply/train/test_sample_0.ply
    Output: /some/path/numpy/train/test_sample_0.npy
"""

import os
import numpy as np
from helper_ply import read_ply, write_ply
from tqdm import tqdm
from pathlib import Path

def write_np_arr_fast(filepath, array):
    """Write a numpy array to a file using memory mapping for efficiency."""
    mmap_file = np.lib.format.open_memmap(filepath, mode='w+', dtype=array.dtype, shape=array.shape)
    mmap_file[:] = array
    del mmap_file

def convert_ply_to_npy(ply_path: str, input_root: str, output_root: str):
    """Convert a single .ply file to .npy and save it in the mirrored directory."""
    # Compute relative path and output path
    rel_path = os.path.relpath(ply_path, input_root)
    output_path = os.path.join(output_root, os.path.splitext(rel_path)[0])

    # Ensure output directory exists
    if os.path.exists(output_path):
        print(f"Skipping {ply_path}, already processed.")
        return output_path  # Skip if already processed
    os.makedirs(output_path, exist_ok=True)

    # Load point cloud
    print(f"Reading {ply_path}")
    data = read_ply(ply_path)
    print(f"Converting {ply_path} to numpy format.")
    xyz = np.stack([data[name] for name in ('x', 'y', 'z')], axis=-1).astype(np.float32).reshape(-1, 3)
    rgb = np.stack([data[name] for name in ('red', 'green', 'blue')], axis=-1).astype(np.float32).reshape(-1, 3)
    if 'class' in data.dtype.names:
        labels = np.array(data['class'], dtype=np.int32).reshape(-1, 1)

    # Save numpy file
    xyz_path = os.path.join(output_path, "points.npy")
    rgb_path = os.path.join(output_path, "colors.npy")
    label_path = os.path.join(output_path, "labels.npy")
    print(f"Saving {xyz_path}")
    write_np_arr_fast(xyz_path, xyz)
    print(f"Saving {rgb_path}")
    write_np_arr_fast(rgb_path, rgb)
    if 'class' in data.dtype.names:
        print(f"Saving {label_path}")
        write_np_arr_fast(label_path, labels)
    return output_path


def process_directory(input_root: str):
    """Find all .ply files and convert them into .npy files under a sibling 'numpy' directory."""
    # The output root is a sibling directory named 'numpy'
    base_dir = os.path.dirname(input_root.rstrip("/"))
    output_root = os.path.join(base_dir, "numpy")

    # Find all .ply files recursively
    ply_files = []
    for dirpath, _, filenames in os.walk(input_root):
        for fname in filenames:
            if fname.lower().endswith(".ply"):
                ply_files.append(os.path.join(dirpath, fname))

    if not ply_files:
        print(f"No .ply files found in {input_root}")
        return

    print(f"Found {len(ply_files)} PLY files.\nConverting to {output_root}...\n")

    for ply_file in tqdm(ply_files, desc="Converting"):
        try:
            convert_ply_to_npy(ply_file, input_root, output_root)
        except Exception as e:
            print(f"❌ Error converting {ply_file}: {e}")

    print(f"\n✅ Conversion complete! Output saved under: {output_root}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert .ply files to .npy under a parallel 'numpy' directory.")
    parser.add_argument(
        "input_dir",
        type=str,
        help="Root directory containing .ply files (e.g., /some/path/ply)"
    )
    args = parser.parse_args()

    process_directory(args.input_dir)
