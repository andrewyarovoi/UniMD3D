import argparse
import os
import glob
import numpy as np
import matplotlib.pyplot as plt

def find_samples(output_root, split):
    # Expect directories: <output_root>/<split>/<scene>/<timestamp> containing coord.npy
    pattern = os.path.join(os.path.abspath(output_root), split, "*", "*")
    candidates = sorted(glob.glob(pattern))
    samples = [d for d in candidates if os.path.isdir(d) and os.path.isfile(os.path.join(d, "coord.npy"))]
    return samples

def load_sample(sample_dir):
    coord = np.load(os.path.join(sample_dir, "coord.npy"))  # (N,3)
    strength_path = os.path.join(sample_dir, "strength.npy")
    strength = np.load(strength_path).reshape(-1) if os.path.isfile(strength_path) else None
    seg_path = os.path.join(sample_dir, "segment.npy")
    labels = np.load(seg_path).reshape(-1) if os.path.isfile(seg_path) else None
    return coord, strength, labels

def build_colors(strength, labels, n_points, mode="auto"):
    # mode: "auto" -> labels if present, else strength; "label" or "intensity" to force
    if mode == "label" or (mode == "auto" and labels is not None):
        # Map labels to colors; unlabeled (-1) as gray
        colors = np.zeros((n_points, 4), dtype=float)
        colors[:] = (0.6, 0.6, 0.6, 0.4)
        valid = labels >= 0
        if np.any(valid):
            max_lbl = int(labels[valid].max())
            cmap = plt.get_cmap("tab20", max(1, max_lbl + 1))
            colors[valid] = cmap(labels[valid] % cmap.N)
            colors[valid, 3] = 0.9  # alpha
        return colors
    else:
        # Use intensity; normalize to [0,1]; fallback to zeros if missing
        if strength is None:
            vals = np.zeros(n_points, dtype=float)
        else:
            vmin = float(np.min(strength))
            vmax = float(np.max(strength))
            denom = (vmax - vmin) if vmax > vmin else 1.0
            vals = (strength - vmin) / denom
        cmap = plt.get_cmap("viridis")
        colors = cmap(vals)
        colors[:, 3] = 0.9
        return colors

def set_axes_equal(ax):
    # Make 3D axes have equal scale
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    x_range = x_limits[1] - x_limits[0]
    y_range = y_limits[1] - y_limits[0]
    z_range = z_limits[1] - z_limits[0]
    max_range = max(x_range, y_range, z_range)
    x_middle = np.mean(x_limits)
    y_middle = np.mean(y_limits)
    z_middle = np.mean(z_limits)
    ax.set_xlim3d([x_middle - max_range/2, x_middle + max_range/2])
    ax.set_ylim3d([y_middle - max_range/2, y_middle + max_range/2])
    ax.set_zlim3d([z_middle - max_range/2, z_middle + max_range/2])

def main():
    parser = argparse.ArgumentParser(description="Visualize preprocessed Waymo point cloud by split and index.")
    parser.add_argument("--output_root", required=True, help="Output root used by preprocess_waymo.py")
    parser.add_argument("--split", required=True, choices=["training", "validation", "testing"], help="Dataset split")
    parser.add_argument("--index", required=True, type=int, help="Index of the frame in the split to visualize")
    parser.add_argument("--max_points", type=int, default=200000, help="Randomly downsample to at most this many points for speed")
    parser.add_argument("--color", choices=["auto", "label", "intensity"], default="auto", help="Coloring mode")
    parser.add_argument("--point_size", type=float, default=0.1, help="Matplotlib scatter point size")
    args = parser.parse_args()

    samples = find_samples(args.output_root, args.split)
    if not samples:
        print(f"No samples found under {args.output_root} / {args.split}")
        return

    if args.index < 0 or args.index >= len(samples):
        print(f"Index {args.index} out of range. Found {len(samples)} samples.")
        return

    sample_dir = samples[args.index]
    coord, strength, labels = load_sample(sample_dir)

    n = coord.shape[0]
    sel = np.arange(n)

    if args.max_points and n > args.max_points:
        rng = np.random.default_rng(42)
        sel = rng.choice(n, size=args.max_points, replace=False)
        coord = coord[sel]
        strength = strength[sel] if strength is not None else None
        labels = labels[sel] if labels is not None else None
        n = coord.shape[0]

    colors = build_colors(strength, labels, n, mode=args.color)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(coord[:, 0], coord[:, 1], coord[:, 2], c=colors, s=args.point_size, linewidths=0, marker=".")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    scene = os.path.basename(os.path.dirname(sample_dir))
    timestamp = os.path.basename(sample_dir)
    ax.set_title(f"{args.split} | idx {args.index} | scene {scene} | ts {timestamp}\n"
                 f"points: {n:,} | color: {args.color}{' (labels)' if labels is not None else ''}")
    set_axes_equal(ax)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()