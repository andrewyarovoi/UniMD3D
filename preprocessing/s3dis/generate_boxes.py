from UniMD3D.preprocessing.generate_boxes import process_all_files
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", default="data/s3dis")
    args = parser.parse_args()

    process_all_files(
        root=args.root_dir,
        xyz_filename="coord.npy",
        instance_filename="instance.npy",
        semantic_filename="segment.npy",
        ignore_labels=[0, 1, 2, 3, 4, 5, 6, 12],
        replace_if_exists=True,
        align_yaw=True,
        # orient_floor_upright=True,
        # floor_index=1
    )