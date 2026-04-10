from UniMD3D.preprocessing.generate_instances import process_all_files
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", default="data/aevascenes")
    args = parser.parse_args()

    process_all_files(
        root=args.root_dir,
        xyz_filename="coord.npy",
        box_filename="boxes.npy",
        semantic_filename="labels.npy",
        replace_if_exists=True,
        max_workers=4
    )