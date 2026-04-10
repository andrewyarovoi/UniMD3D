import argparse
from pathlib import Path
import shutil
import subprocess
import pandas as pd
from scipy.spatial.transform import Rotation as R
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import numpy as np
import os
import tqdm, time

ARkitscense_url = 'https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1'
TRAINING, VALIDATION = 'Training', 'Validation'

def write_class_idx_map(global_object_map, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(global_object_map, f, indent=4, ensure_ascii=False)

def build_global_object_map(root_path, subsets):
    global_object_set = set()
    for subset_name, subdirs in subsets.items():
        for subdir in tqdm.tqdm(subdirs, desc=f"Collecting class names in {subset_name}"):
            json_path = os.path.join(root_path, subset_name, subdir, f"{subdir}_3dod_annotation.json")
            if not os.path.isfile(json_path):
                print(f'WARNING: JSON file not found, skipping: {json_path}')
                continue
            with open(json_path, 'r') as f:
                json_data = json.load(f)
            
            for box in json_data["data"]:
                label = box["label"]
                global_object_set.add(label)

    global_object_list = sorted(list(global_object_set))
    global_object_map = {idx: name for idx, name in enumerate(global_object_list)}
    global_object_map_reverse = {name: idx for idx, name in enumerate(global_object_list)}
    return global_object_map, global_object_map_reverse

def convert_json_to_numpy(subset_dir, subdir, global_object_map_reverse):
    json_file = os.path.join(subset_dir, subdir, f'{subdir}_3dod_annotation.json')
    if not os.path.isfile(json_file):
        print(f'WARNING: JSON file not found, skipping conversion: {json_file}')
        return

    with open(json_file, 'r') as f:
        json_data = json.load(f)

    boxes = []
    for box in json_data["data"]:
        trans = np.array(box["segments"]["obbAligned"]["centroid"], dtype=np.float32)
        dims = np.array(box["segments"]["obbAligned"]["axesLengths"], dtype=np.float32)
        rot = np.array(box["segments"]["obbAligned"]["normalizedAxes"], dtype=np.float32).reshape(3, 3).T
        quat_xyzw = R.from_matrix(rot).as_quat()
        label = np.float32(global_object_map_reverse[box["label"]])
        boxes.append([
            *quat_xyzw, *trans, *dims, label
        ])

    boxes_arr = np.array(boxes, dtype=np.float32).reshape(-1, 11)
    np.save(os.path.join(subset_dir, subdir, "boxes.npy"), boxes_arr)

def convert_all_json_to_numpy(root_dir, subsets, global_object_map_reverse):
    for subset_name, subdirs in subsets.items():
        for subdir in tqdm.tqdm(subdirs, desc=f"Generating box.npy files for {subset_name}"):
            convert_json_to_numpy(os.path.join(root_dir, subset_name), subdir, global_object_map_reverse)

def delete_directory(dirpath: str):
    path = Path(dirpath)
    if path.exists():
        shutil.rmtree(path)


def copy_json_file(src, dst, json_file_name):
    src_filepath, dst_filepath = os.path.join(src, json_file_name), os.path.join(dst, json_file_name)
    if not os.path.isfile(src_filepath):
        print(f'WARNING: source file not found, skipping copy: {src_filepath}')
        return True

    # print(f"Copying file to {dst_filepath}")
    try:
        subprocess.check_call(
            f"cp {json_file_name} {dst_filepath}", 
            shell=True, 
            cwd=src,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
    except Exception as e:
        print(f'Error copying {src_filepath}, error: {e}')
        return False
    return True


def download_file(url, file_name, dst):
    os.makedirs(dst, exist_ok=True)
    filepath = os.path.join(dst, file_name)
    if os.path.isfile(filepath):
        print(f'WARNING: skipping download of existing file: {filepath}')
        return True

    # print(f"Downloading file {filepath}")
    download_successful = False
    failure_count = 0
    while not download_successful and failure_count < 100:
        try:
            subprocess.check_call(
                f"curl {url} -o {file_name}.tmp --fail", 
                shell=True, 
                cwd=dst,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)
            os.rename(filepath + ".tmp", filepath)
            download_successful = True
        except Exception as e:
            failure_count += 1
            time.sleep(1)
    if failure_count >= 100:
        print(f'Error downloading {url} after 100 attempts.')
        return False
    return True


def unzip_file(file_name, dst, keep_zip=True):
    filepath = os.path.join(dst, file_name)
    # print(f"Unzipping zip file {filepath}")
    try:
        subprocess.check_call(
            f"unzip -oq {filepath} -d {dst}", 
            shell=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
    except Exception as e:
        print(f'Error unzipping {filepath}, error: {e}')
        return False
    if not keep_zip:
        os.remove(filepath)
    return True


def get_metadata(root_dir):
    filename = "metadata.csv"
    url = f"{ARkitscense_url}/threedod/{filename}"
    if not download_file(url, filename, os.path.abspath(root_dir)):
        return None
    return pd.read_csv(os.path.join(root_dir, filename))

def process_single_subdir(root_dir, subset_name, subdir, tmp_dir):
    """Process one scene safely — each gets its own temporary folder."""

    if os.path.isfile(os.path.join(root_dir, subset_name, subdir, f"{subdir}_3dod_annotation.json")):
        return  # already exists

    sub_tmp_dir = os.path.join(tmp_dir, subdir)
    os.makedirs(sub_tmp_dir, exist_ok=True)
    try:
        dst_dir = os.path.join(root_dir, subset_name, subdir)
        url = f"{ARkitscense_url}/threedod/{subset_name}/{subdir}.zip"
        file_name = f"{subdir}.zip"

        # Download + unzip
        if download_file(url, file_name, sub_tmp_dir):
            zip_path = os.path.join(sub_tmp_dir, file_name)
            if file_name.endswith(".zip") and os.path.isfile(zip_path):
                unzip_file(file_name, sub_tmp_dir, keep_zip=False)

            # Copy over the json file
            copy_json_file(os.path.join(sub_tmp_dir, subdir), dst_dir, f"{subdir}_3dod_annotation.json")

    except Exception as e:
        print(f"Error processing {subdir}: {e}")
    finally:
        delete_directory(sub_tmp_dir)  # always clean up
        

def process_subset(root_dir, subset_name, subdirs, tmp_dir, max_workers=4):
    """Parallelized version of subset processing (thread-safe temp dirs)."""
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_single_subdir, root_dir, subset_name, subdir, tmp_dir): subdir
            for subdir in subdirs
        }
        for future in tqdm.tqdm(as_completed(futures), total=len(futures), desc=f"Processing {subset_name}"):
            subdir = futures[future]
            try:
                future.result()
            except Exception as e:
                print(f"Error in subdir {subdir}: {e}")


def append_class_indices(subset_root, subdirs, class_dict):
    for subdir in tqdm.tqdm(subdirs, desc=f"Appending class indices in {subset_root}"):
        box_path = os.path.join(subset_root, subdir, "boxes.npy")
        label_path = os.path.join(subset_root, subdir, "labels.txt")

        boxes = np.load(box_path)
        with open(label_path, "r", encoding="utf-8") as f:
            labels = [line.strip() for line in f]
        class_indices = np.array([class_dict[label] for label in labels], dtype=np.int32)
        boxes = np.hstack((boxes, class_indices[:, None]))
        np.save(box_path, boxes)
        os.remove(label_path)


def download_data(root_dir: str):
    metadata = get_metadata(root_dir)
    if metadata is None:
        print("Error retrieving metadata for dataset 3dod")
        return

    root_dir = os.path.abspath(root_dir)
    subsets = {TRAINING: sorted(os.listdir(os.path.join(root_dir, TRAINING))),
               VALIDATION: sorted(os.listdir(os.path.join(root_dir, VALIDATION)))}

    print("Downloading annotation files.")
    tmp_dir = os.path.join(root_dir, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    for subset_name, subdirs in subsets.items():
        subdirs = [d for d in subdirs if os.path.isdir(os.path.join(root_dir, subset_name, d))]
        process_subset(root_dir, subset_name, subdirs, tmp_dir)
    delete_directory(tmp_dir)

    print("Building global object set.")
    global_object_map, global_object_map_reverse = build_global_object_map(root_dir, subsets)
    write_class_idx_map(global_object_map, os.path.join(root_dir, "arkitscenes_class_idx_map.json"))
    
    print("Generating boxes.npy files.")
    convert_all_json_to_numpy(root_dir, subsets, global_object_map_reverse)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", default="data")
    args = parser.parse_args()
    download_data(args.root_dir)