"""
merge_tblogs.py

A utility script to merge multiple TensorBoard log directories sequentially.
This is particularly useful when a training run is resumed from a checkpoint, 
resulting in multiple separate TensorBoard log directories that overlap in steps.

Usage:
    python merge_tblogs.py --out <output_dir> [options] [directories...]

Arguments:
    --out <path>            : (Required) The path where the merged event file will be saved.
    --root <path>           : (Optional) Base directory to search for 'tb_logs' or to resolve relative directory paths.
    directories             : (Optional) A list of specific run directories to merge. The order determines priority 
                              (later directories overwrite earlier ones in case of overlapping steps).

Examples:
    1. Merge automatically found 'tb_logs' within a root directory (sorted by numbers in their paths):
       python merge_tblogs.py --root /path/to/experiment --out /path/to/merged_logs

    2. Merge specific directories with explicit priority:
       python merge_tblogs.py --out /path/to/merged_logs /path/to/run1 /path/to/run2

    3. Merge specific directories relative to a root:
       python merge_tblogs.py --root /path/to/experiment --out /path/to/merged_logs run1 run2

How it works:
If runs overlap in steps, the run that appears *later* in the list (or has a higher number in its path 
when auto-discovered) takes precedence. Events from earlier runs that occur at or after the start step 
of a later run are discarded to prevent duplicate or overlapping points on the graphs.
"""

import os
# Suppress TensorFlow C++ logging warnings before importing tensorflow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf
from tensorboard.compat.proto import event_pb2
import glob
import argparse
from pathlib import Path
import re

def extract_number(path):
    """
    Extracts purely numeric characters from a string or path. 
    Useful for sorting directories that end in numbers.
    
    Args:
        path (str or Path): The path string to process.
        
    Returns:
        int: The integer representation of the extracted digits, or 0 if none found.
    """
    digits = re.sub(r'\D', '', str(path))
    return int(digits) if digits else 0

def get_start_step(log_dir):
    """
    Finds the first scalar/data summary step logged in a given TensorBoard directory.
    
    Args:
        log_dir (str): Path to the TensorBoard log directory.
        
    Returns:
        int or float: The minimum step found, or float('inf') if no valid events/files are present.
    """
    events_files = glob.glob(os.path.join(log_dir, "*events.out.tfevents*"))
    if not events_files:
        return float('inf')
        
    min_step = float('inf')
    for file in events_files:
        for record in tf.data.TFRecordDataset(file):
            event = event_pb2.Event.FromString(record.numpy())
            if event.HasField('summary') and event.step > 0:
                min_step = min(min_step, event.step)
                
    if min_step == float('inf'):
        print(f"Warning: Could not find any steps in {log_dir}. Falling back to threshold = 0.")
        min_step = 0
        
    return min_step

def merge_tensorboard_logs(log_dirs, output_dir):
    """
    Merges multiple TensorBoard log directories sequentially.
    
    If runs overlap in steps, the run that appears *later* in the `log_dirs` list 
    will take precedence. Events from earlier runs that occur at or after the start 
    step of a later run will be discarded to prevent duplicate/overlapping graphs.
    
    Args:
        log_dirs (list of str): Paths to run directories to merge. Order dictates priority (later = higher).
        output_dir (str): Path where the merged event file will be saved.
    """
    if not log_dirs:
        print("Error: No directories provided to merge.")
        return

    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "events.out.tfevents.merged")
    writer = tf.io.TFRecordWriter(output_file)

    # Filter out invalid paths or fallback to inner `tb_logs` if present
    valid_log_dirs = []
    for d in log_dirs:
        if glob.glob(os.path.join(d, "*events.out.tfevents*")):
            valid_log_dirs.append(d)
        elif glob.glob(os.path.join(d, "tb_logs", "*events.out.tfevents*")):
            valid_log_dirs.append(os.path.join(d, "tb_logs"))
        else:
            print(f"Skipping {d}: no event files found.")
            
    if not valid_log_dirs:
        print("Error: Could not find event files in any of the provided directories.")
        return

    log_dirs = valid_log_dirs

    print("Scanning runs to find overlap thresholds...")
    start_steps = []
    for d in log_dirs:
        start_steps.append(get_start_step(d))

    for i, d in enumerate(log_dirs):
        print(f"Run {i+1} ({d}) starts at step {start_steps[i]}")

    # For each run, determine the maximum step it is allowed to write up to.
    # It can only write safely until the minimum starting step of all *subsequent* runs.
    max_valid_steps = []
    for i in range(len(log_dirs)):
        if i + 1 < len(log_dirs):
            max_valid_step = min(start_steps[i+1:])
        else:
            max_valid_step = float('inf')
        max_valid_steps.append(max_valid_step)

    total_events_written = 0

    # Write events to the merged file
    for i, file_dir in enumerate(log_dirs):
        events_files = glob.glob(os.path.join(file_dir, "*events.out.tfevents*"))
        count = 0
        max_step = max_valid_steps[i]
        
        for file in events_files:
            for record in tf.data.TFRecordDataset(file):
                event = event_pb2.Event.FromString(record.numpy())
                # Only keep setup/metadata events (no summary) OR events occurring before the max allowed step
                if not event.HasField('summary') or event.step < max_step:
                    writer.write(record.numpy())
                    count += 1
                    
        print(f"Wrote {count} events from Run {i+1} ({file_dir}) (max valid step: {max_step})")
        total_events_written += count

    writer.close()
    print(f"Success! Wrote a total of {total_events_written} events.")
    print(f"Merged logs saved to: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge TensorBoard logs with overwrite.")
    parser.add_argument("--root", type=str, help="Base directory to search for 'tb_logs' subdirectories if no specific directories are provided.")
    parser.add_argument("--out", required=True, type=str, help="Path to save the merged run")
    parser.add_argument("directories", nargs="*", help="Paths to run directories to merge (in order of priority, later ones overwrite earlier ones).")
    
    args = parser.parse_args()
    
    dirs_to_merge = args.directories
    
    # If specific directories are provided, resolve them relative to --root if provided
    if dirs_to_merge:
        if args.root:
            dirs_to_merge = [os.path.join(args.root, d) for d in dirs_to_merge]
    else:
        # If no directories provided, attempt to auto-discover all internal `tb_logs` via the --root directory
        if not args.root:
            parser.error("Must provide either a list of directories or a --root to search.")
        print(f"No directories provided. Searching for 'tb_logs' in {args.root}...")
        
        found_dirs = [str(p) for p in Path(args.root).rglob('tb_logs') if p.is_dir()]
        
        if not found_dirs:
            print(f"Error: Could not find any 'tb_logs' subdirectories in {args.root}")
            exit(1)
            
        # Sort folders purely by the integers in their paths to establish chronological/resumed priority
        found_dirs.sort(key=extract_number)
        dirs_to_merge = found_dirs
        print(f"Found {len(dirs_to_merge)} directories. Sorting them in numerical priority order.")

    merge_tensorboard_logs(dirs_to_merge, args.out)