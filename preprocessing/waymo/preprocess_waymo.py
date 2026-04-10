"""
Preprocessing Script for Waymo Open Dataset

Author: Andrew Yarovoi (ayarovoi3@gatech.edu)
Based on Work By: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
from pathlib import Path
import glob
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np
import tensorflow.compat.v1 as tf
from scipy.spatial.transform import Rotation as R

from waymo_open_dataset.utils import frame_utils
from waymo_open_dataset.utils import transform_utils
from waymo_open_dataset.utils import range_image_utils
from waymo_open_dataset import dataset_pb2 as open_dataset


def create_lidar(frame):
    """Parse the lidar point cloud for both returns and return (N,4) velodyne array
    and the corresponding valid masks.

    Returns:
      velodyne: np.ndarray shape (N,4) where columns are [x, y, z, intensity]
      valid_masks: [valid_masks_return1_list, valid_masks_return2_list]
                   where each entry is a list of per-laser boolean masks.
    """
    (
        range_images,
        camera_projections,
        segmentation_labels,
        range_image_top_pose,
    ) = frame_utils.parse_range_image_and_camera_projection(frame)

    points_r1, _, valid_masks_r1 = convert_range_image_to_point_cloud(
        frame,
        range_images,
        camera_projections,
        range_image_top_pose,
        ri_index=0,
        keep_polar_features=True,
    )
    points_r2, _, valid_masks_r2 = convert_range_image_to_point_cloud(
        frame,
        range_images,
        camera_projections,
        range_image_top_pose,
        ri_index=1,
        keep_polar_features=True,
    )

    # concatenate all lidar points for both returns
    pts_all = np.concatenate(points_r1, axis=0) if points_r1 else np.zeros((0, 6), dtype=float)
    pts_all_ri2 = np.concatenate(points_r2, axis=0) if points_r2 else np.zeros((0, 6), dtype=float)
    points_all = np.concatenate([pts_all, pts_all_ri2], axis=0)

    # keep x,y,z from polar->cartesian output layout and intensity from original polar data
    # original code used: np.c_[points_all[:, 3:6], points_all[:, 1]]
    velodyne = np.c_[points_all[:, 3:6], points_all[:, 1]].astype(np.float32).reshape(-1, 4)

    # return valid masks as the original script structured them: [valid_masks, valid_masks_ri2]
    valid_masks = [valid_masks_r1, valid_masks_r2]
    return velodyne, valid_masks


def create_label(frame):
    range_images, _, segmentation_labels, _ = frame_utils.parse_range_image_and_camera_projection(frame)

    point_labels_r1 = convert_range_image_to_point_cloud_labels(frame, range_images, segmentation_labels, ri_index=0)
    point_labels_r2 = convert_range_image_to_point_cloud_labels(frame, range_images, segmentation_labels, ri_index=1)

    pl_all = np.concatenate(point_labels_r1, axis=0) if point_labels_r1 else np.zeros((0, 2), dtype=int)
    pl_all_ri2 = np.concatenate(point_labels_r2, axis=0) if point_labels_r2 else np.zeros((0, 2), dtype=int)
    point_labels_all = np.concatenate([pl_all, pl_all_ri2], axis=0)
    return point_labels_all


def create_boxes(frame):
    """Parse and return boxes and additional data (num_points_in_box, difficulty).
    Returns:
      boxes: float32 array shape (-1, 11)
      additional_data: int32 array shape (-1, 2)
    """
    boxes = []
    additional_data = []

    for label in frame.laser_labels:
        num_points_in_box = label.num_lidar_points_in_box
        if num_points_in_box == 0:
            continue

        box = label.box
        # heading around z axis -> quaternion
        rot = R.from_euler("z", box.heading).as_quat()

        obj_type = int(label.type)
        obj_type = obj_type if obj_type <= 4 else -1
        difficulty = label.detection_difficulty_level

        row = [*rot,
               box.center_x, box.center_y, box.center_z,
               box.length, box.width, box.height,
               obj_type]
        boxes.append(row)
        additional_data.append([num_points_in_box, difficulty])

    if boxes:
        boxes_arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 11)
    else:
        boxes_arr = np.zeros((0, 11), dtype=np.float32)

    if additional_data:
        add_arr = np.asarray(additional_data, dtype=np.int32).reshape(-1, 2)
    else:
        add_arr = np.zeros((0, 2), dtype=np.int32)

    return boxes_arr, add_arr


def convert_range_image_to_cartesian(
    frame, range_images, range_image_top_pose, ri_index=0, keep_polar_features=False
):
    """Convert range images from polar coordinates to Cartesian coordinates.

    Args:
      frame: open dataset frame
      range_images: A dict of {laser_name, [range_image_first_return,
        range_image_second_return]}.
      range_image_top_pose: range image pixel pose for top lidar.
      ri_index: 0 for the first return, 1 for the second return.
      keep_polar_features: If true, keep the features from the polar range image
        (i.e. range, intensity, and elongation) as the first features in the
        output range image.

    Returns:
      dict of {laser_name, (H, W, D)} range images in Cartesian coordinates. D
        will be 3 if keep_polar_features is False (x, y, z) and 6 if
        keep_polar_features is True (range, intensity, elongation, x, y, z).
    """
    cartesian_range_images = {}
    frame_pose = tf.convert_to_tensor(np.array(frame.pose.transform, dtype=np.float32).reshape(4, 4))

    # top-pose is read as a flat list; reshape using provided dims ([H, W, 6])
    range_image_top_pose_tensor = tf.reshape(
        tf.convert_to_tensor(value=range_image_top_pose.data),
        range_image_top_pose.shape.dims,
    )

    # rotation (3x3) and translation (3) for top pose ([H, W, 3, 3])
    range_image_top_pose_rot = transform_utils.get_rotation_matrix(
        range_image_top_pose_tensor[..., 0],
        range_image_top_pose_tensor[..., 1],
        range_image_top_pose_tensor[..., 2],
    )
    range_image_top_pose_trans = range_image_top_pose_tensor[..., 3:]
    range_image_top_pose_tf = transform_utils.get_transform(
        range_image_top_pose_rot, range_image_top_pose_trans
    )

    for calib in frame.context.laser_calibrations:
        range_image = range_images[calib.name][ri_index]

        if len(calib.beam_inclinations) == 0:
            beam_inclinations = range_image_utils.compute_inclination(
                tf.constant([calib.beam_inclination_min, calib.beam_inclination_max]),
                height=range_image.shape.dims[0],
            )
        else:
            beam_inclinations = tf.constant(calib.beam_inclinations)

        beam_inclinations = tf.reverse(beam_inclinations, axis=[-1])
        extrinsic = np.array(calib.extrinsic.transform, dtype=np.float32).reshape(4, 4)

        range_image_tensor = tf.reshape(tf.convert_to_tensor(value=range_image.data), range_image.shape.dims)

        pixel_pose_local = None
        frame_pose_local = None
        if calib.name == open_dataset.LaserName.TOP:
            # expand dims to match extract_point_cloud_from_range_image signature
            pixel_pose_local = tf.expand_dims(range_image_top_pose_tf, axis=0)
            frame_pose_local = tf.expand_dims(frame_pose, axis=0)

        range_image_cartesian = range_image_utils.extract_point_cloud_from_range_image(
            tf.expand_dims(range_image_tensor[..., 0], axis=0),
            tf.expand_dims(extrinsic, axis=0),
            tf.expand_dims(tf.convert_to_tensor(value=beam_inclinations), axis=0),
            pixel_pose=pixel_pose_local,
            frame_pose=frame_pose_local,
        )

        range_image_cartesian = tf.squeeze(range_image_cartesian, axis=0)

        if keep_polar_features:
            # Prepend polar features range/intensity/elongation to the cartesian coords
            range_image_cartesian = tf.concat([range_image_tensor[..., 0:3], range_image_cartesian], axis=-1)

        cartesian_range_images[calib.name] = range_image_cartesian

    return cartesian_range_images


def convert_range_image_to_point_cloud(
    frame, range_images, camera_projections, range_image_top_pose, ri_index=0, keep_polar_features=False
):
    """Convert range images to lists of point clouds, camera projections, and masks.

    Args:
      frame: open dataset frame
      range_images: A dict of {laser_name, [range_image_first_return,
        range_image_second_return]}.
      camera_projections: A dict of {laser_name,
        [camera_projection_from_first_return,
        camera_projection_from_second_return]}.
      range_image_top_pose: range image pixel pose for top lidar.
      ri_index: 0 for the first return, 1 for the second return.
      keep_polar_features: If true, keep the features from the polar range image
        (i.e. range, intensity, and elongation) as the first features in the
        output range image.

    Returns lists:
      points: list of ndarrays, each [M, D] where D==3 or 6 (if keep_polar_features)
      cp_points: list of ndarrays (camera projections)
      valid_masks: list of boolean masks per-laser (H x W) where range>0
    """
    calibrations = sorted(frame.context.laser_calibrations, key=lambda c: c.name)
    points = []
    cp_points = []
    valid_masks = []

    cartesian_range_images = convert_range_image_to_cartesian(
        frame, range_images, range_image_top_pose, ri_index, keep_polar_features
    )

    for calib in calibrations:
        range_image = range_images[calib.name][ri_index]
        range_image_tensor = tf.reshape(tf.convert_to_tensor(value=range_image.data), range_image.shape.dims)
        range_image_mask = range_image_tensor[..., 0] > 0

        range_image_cartesian = cartesian_range_images[calib.name]
        # gather only valid points
        points_tensor = tf.gather_nd(range_image_cartesian, tf.compat.v1.where(range_image_mask))

        cp = camera_projections[calib.name][ri_index]
        cp_tensor = tf.reshape(tf.convert_to_tensor(value=cp.data), cp.shape.dims)
        cp_points_tensor = tf.gather_nd(cp_tensor, tf.compat.v1.where(range_image_mask))

        points.append(points_tensor.numpy())
        cp_points.append(cp_points_tensor.numpy())
        valid_masks.append(range_image_mask.numpy())

    return points, cp_points, valid_masks


def convert_range_image_to_point_cloud_labels(
    frame, range_images, segmentation_labels, ri_index=0
):
    """Convert segmentation labels from range images to point clouds.

    Args:
    frame: open dataset frame
    range_images: A dict of {laser_name, [range_image_first_return,
    range_image_second_return]}.
    segmentation_labels: A dict of {laser_name, [range_image_first_return,
    range_image_second_return]}.
    ri_index: 0 for the first return, 1 for the second return.

    Returns:
    point_labels: {[N, 2]} list of 3d lidar points's segmentation labels. 0 for
    points that are not labeled.
    """
    calibrations = sorted(frame.context.laser_calibrations, key=lambda c: c.name)
    point_labels = []
    for calib in calibrations:
        range_image = range_images[calib.name][ri_index]
        range_image_tensor = tf.reshape(tf.convert_to_tensor(range_image.data), range_image.shape.dims)
        range_image_mask = range_image_tensor[..., 0] > 0

        if calib.name in segmentation_labels:
            sl = segmentation_labels[calib.name][ri_index]
            sl_tensor = tf.reshape(tf.convert_to_tensor(sl.data), sl.shape.dims)
            sl_points_tensor = tf.gather_nd(sl_tensor, tf.where(range_image_mask))
        else:
            num_valid_point = tf.math.reduce_sum(tf.cast(range_image_mask, tf.int32))
            sl_points_tensor = tf.zeros([num_valid_point, 2], dtype=tf.int32)

        point_labels.append(sl_points_tensor.numpy())

    return point_labels


def handle_process(file_path, output_root, test_frame_list):
    file_name = os.path.basename(file_path)
    split = os.path.basename(os.path.dirname(file_path))
    print(f"Parsing {split}/{file_name}")
    save_path = Path(output_root) / split / file_name.split(".")[0]

    data_group = tf.data.TFRecordDataset(file_path, compression_type="")
    for data in data_group:
        frame = open_dataset.Frame()
        frame.ParseFromString(bytes(data.numpy()))
        context_name = frame.context.name
        timestamp = str(frame.timestamp_micros)

        if split != "testing":
            # for training and validation frame, extract only labelled frames
            if not frame.lasers[0].ri_return1.segmentation_label_compressed:
                continue
        else:
            # for testing frame, extract only if listed in test_frame_list
            if f"{context_name},{timestamp}" not in test_frame_list:
                continue

        os.makedirs(save_path / timestamp, exist_ok=True)

        # extract point cloud and masks
        point_cloud, valid_masks = create_lidar(frame)
        # the original script flattened then reshaped back to (-1,4). Keep same final shape.
        point_cloud = point_cloud.reshape(-1, 4)

        coord = point_cloud[:, :3]  # shape (N,3)
        strength = np.tanh(point_cloud[:, 3].reshape(-1, 1))  # shape (N,1)

        pose = np.array(frame.pose.transform, np.float32).reshape(4, 4)
        mask = np.array(valid_masks, dtype=object)

        np.save(save_path / timestamp / "coord.npy", coord)
        np.save(save_path / timestamp / "strength.npy", strength)
        np.save(save_path / timestamp / "pose.npy", pose)

        # save mask for reverse prediction
        if split != "training":
            np.save(save_path / timestamp / "mask.npy", mask)

        # save label and boxes for labelled splits
        if split != "testing":
            # create_label returns [N,2], original code used [:,1] - 1
            label = create_label(frame)[:, 1].reshape(-1, 1) - 1
            np.save(save_path / timestamp / "segment.npy", label)

            boxes, additional_data = create_boxes(frame)
            np.save(save_path / timestamp / "boxes.npy", boxes)
            np.save(save_path / timestamp / "boxes_additional.npy", additional_data)


def main():
    parser = argparse.ArgumentParser(description="Waymo Open Dataset preprocessing")
    parser.add_argument("--dataset_root", required=True, help="Path to the Waymo dataset")
    parser.add_argument("--output_root", required=True, help="Output path where train/val folders will be located")
    parser.add_argument(
        "--splits",
        required=True,
        nargs="+",
        choices=["training", "validation", "testing"],
        help="Splits to process (training, validation, testing).",
    )
    parser.add_argument("--num_workers", default=mp.cpu_count(), type=int, help="Num workers for preprocessing.")
    args = parser.parse_args()

    # load file list
    file_list = {}
    root_abs = os.path.abspath(args.dataset_root)
    for split in args.splits:
        file_list[split] = sorted(glob.glob(os.path.join(root_abs, split, "*.tfrecord")))

    # confirm expected number of files if split present
    if "training" in args.splits:
        assert len(file_list["training"]) == 798
    if "validation" in args.splits:
        assert len(file_list["validation"]) == 202
    if "testing" in args.splits:
        assert len(file_list["testing"]) == 150

    # Create output directories
    out_root_abs = os.path.abspath(args.output_root)
    for split in args.splits:
        os.makedirs(os.path.join(out_root_abs, split), exist_ok=True)

    all_items = [x for values in file_list.values() for x in values]

    # Load test frame list
    test_frame_file = os.path.join(os.path.dirname(__file__), "3d_semseg_test_set_frames.txt")
    with open(test_frame_file, "r") as f:
        test_frame_list = [x.rstrip() for x in f]

    # Preprocess data using multiprocessing
    print("Processing scenes...")
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        # map produces an iterator; we don't need its return values
        list(
            pool.map(
                handle_process,
                all_items,
                repeat(args.output_root),
                repeat(test_frame_list),
            )
        )


if __name__ == "__main__":
    main()
