#!/usr/bin/env python3
"""
Recursively convert all .txt files into .npy files for the Semantic3D dataset.

Example:
    Input:  /some/path/raw
    Output: /some/path/train/xxx_xxx.npy
"""

from pathlib import Path
import numpy as np
import argparse

label_file_map = {
    "stgallencathedral_station6_intensity_rgb": "stgallencathedral6",
    "stgallencathedral_station3_intensity_rgb": "stgallencathedral3",
    "stgallencathedral_station1_intensity_rgb": "stgallencathedral1",
    "sg28_station5_xyz_intensity_rgb": "sg28_5",
    "sg28_station2_intensity_rgb": "sg28_2",
    "sg27_station10_intensity_rgb": "sg27_10",
    "sg27_station8_intensity_rgb": "sg27_8",
    "sg27_station6_intensity_rgb": "sg27_6",
    "sg27_station3_intensity_rgb": "sg27_3",
    "marketplacefeldkirch_station7_intensity_rgb": "marketsquarefeldkirch7",
    "marketplacefeldkirch_station4_intensity_rgb": "marketsquarefeldkirch4",
    "marketplacefeldkirch_station1_intensity_rgb": "marketsquarefeldkirch1",
    "castleblatten_station5_xyz_intensity_rgb": "castleblatten5",
    "castleblatten_station1_intensity_rgb": "castleblatten1",
    "birdfountain_station1_xyz_intensity_rgb": "birdfountain1",
    "station1_xyz_intensity_rgb": "neugasse_station1_xyz_intensity_rgb"
}

def processs_scan(in_path, out_dir, sample_res):
    """Process a single scan given its path and name."""
    # Setup input and output paths
    input_point_path = in_path
    
    out_dir.mkdir(parents=True, exist_ok=True)

    if (out_dir / "labels.npy").exists():
        print(f"Output already exists at {out_dir}, skipping...")
        return

    if in_path.stem in label_file_map:
        input_label_path = in_path.with_name(label_file_map[in_path.stem]).with_suffix('.labels')
    else:
        input_label_path = in_path.with_suffix('.labels')

    # Convert .txt to .npy
    print("Loading cloud")
    cloud = np.loadtxt(input_point_path, dtype=np.float32)

    assert(cloud.shape[1] == 7), f"Expected 7 columns in point cloud, got {cloud.shape[1]}"

    if (sample_res > 0.0):
        print("Downsampling cloud")

        # Downsample point cloud in chunks to avoid memory issues
        downsampled_idxs = []
        chunk_size = int(1e8)
        num_chunks = np.ceil(cloud.shape[0] / chunk_size).astype(np.int32)
        for c in range(num_chunks):
            print(f"  Processing chunk {c+1}/{num_chunks}")
            start = c * chunk_size
            end = min((c + 1) * chunk_size, cloud.shape[0])
            chunk = cloud[start:end, :3]
            coords = np.floor(chunk / sample_res).astype(np.int32)
            _, unique_idx = np.unique(coords, axis=0, return_index=True)
            downsampled_idxs.append(start + unique_idx)
        downsampled_idxs = np.concatenate(downsampled_idxs, axis=0)

        # Further remove duplicates from the combined downsampled indices
        if num_chunks > 1:
            print("  Removing duplicates from combined downsampled indices")
            coords = np.floor(cloud[downsampled_idxs, :3] / sample_res).astype(np.int32)
            _, unique_idx = np.unique(coords, axis=0, return_index=True)
            unique_idx = downsampled_idxs[unique_idx]
        else:
            unique_idx = downsampled_idxs

        cloud = cloud[unique_idx, :]

        # Get the labels
        print("Loading labels")
        labels = np.loadtxt(input_label_path, dtype=np.int32).reshape(-1, 1)
        labels = labels[unique_idx, :]
    else:
        print("Loading labels")
        labels = np.loadtxt(input_label_path, dtype=np.int32).reshape(-1, 1)

    xyz = cloud[:, :3]
    intensity = cloud[:, 3].reshape(-1, 1)
    rgb = cloud[:, 4:]

    # Save the processed point cloud
    print(f"Saving to {cloud.shape[0]} points to {out_dir}")
    np.save(out_dir / "xyz.npy", xyz)
    np.save(out_dir / "intensity.npy", intensity)
    np.save(out_dir / "color.npy", rgb)
    np.save(out_dir / "labels.npy", labels)

def process_directory(input_root: str, sample_res: float):
    """Process all scans in the input directory."""
    # Setup input and output paths
    splits = ['train', 'test']

    if (sample_res <= 0):
        process_name = "full_res"
    else:
        process_name = "sampled-" + str(sample_res).replace('.', '_')
    
    in_paths = []
    out_paths = []
    for split in splits:
        files = [p for p in (Path(input_root) / "raw" / split).iterdir() if p.suffix == '.txt']
        in_paths.extend(files)
        out_paths += [Path(input_root) / process_name / split / f.stem for f in files]

    for i in range(len(in_paths)):
        print(f"Processing {in_paths[i]}")
        processs_scan(in_paths[i], out_paths[i], sample_res)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_root", 
        type=str, 
        required=True,
        help="Path to the root directory containing Semantic3D data.")
    parser.add_argument(
        "--sample_res", 
        type=float, 
        required=False,
        help="Resolution to sample the point cloud at.",
        default=0.05)
    
    args = parser.parse_args()
    process_directory(args.input_root, args.sample_res)
