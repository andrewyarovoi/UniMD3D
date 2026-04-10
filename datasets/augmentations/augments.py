import numpy as np
import torch
import copy, random, numbers
from collections.abc import Mapping, Sequence, Callable
from UniMD3D.datasets.core.metadata import ScanType
from scipy.spatial.transform import Rotation as R
import scipy.ndimage
import scipy.interpolate
from typing import Union, Optional, List

class BaseAugment:
    def __call__(self, data):
        return self._process(data)

    def _process(self, item):
        # Process list or tuple of items recursively
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            return [self._process(x) for x in item]
        if isinstance(item, Mapping):
            return self._process_dict(item)
        raise TypeError(
            f"{self.__class__.__name__} expected dict or list of dicts, got {type(item)}"
        )

    # Child classes must implement this method
    def _process_dict(self, data: dict) -> dict:
        raise NotImplementedError(f"{self.__class__.__name__} must implement _process_dict()")
    
    def _extract_mask_from_dict(self, data: dict, mask: np.ndarray, duplicate: bool = False) -> dict:
        """
        Filter dict arrays by a boolean mask. Non-array elements or arrays with a different
        first dimension are copied as-is.
        """
        mask = mask.astype(bool)
        out = {} if duplicate else data

        for key, val in data.items():
            if isinstance(val, np.ndarray) and val.shape[0] == mask.shape[0]:
                out[key] = val[mask].copy() if duplicate else val[mask]
            elif duplicate:
                out[key] = copy.deepcopy(val)
        return out

    def _extract_indices_from_dict(self, data: dict, indices: np.ndarray, duplicate: bool = False) -> dict:
        """
        Filter dict arrays by indices. Non-array elements or arrays with first dimension size <= 1 are copied as-is.
        """
        out = {} if duplicate else data
        N = data['xyz'].shape[0]

        for key, val in data.items():
            if isinstance(val, np.ndarray) and val.shape[0] == N:
                out[key] = val[indices].copy() if duplicate else val[indices]
            elif duplicate:
                out[key] = copy.deepcopy(val)
        return out

def EvaluateCorners(
        boxes: np.ndarray, 
        eval_function: Callable[[np.ndarray], np.ndarray], 
        min_in_count: int = 8) -> np.ndarray:
    """
    Converts the (M,11) boxes to (M,8,3) corners, then applies the eval function to each corner and returns a (M,) mask, where true means the all box corners returned true from eval_function.

    Args:
        boxes: (M, 11) array of bounding boxes in (qx, qy, qz, qw, x, y, z, l, w, h, class_id) format.
        eval_function: Function that takes (N, 3) points and returns (N,) boolean mask.
    """
    if boxes.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    
    quats = boxes[:, :4]
    centers = boxes[:, 4:7]
    dims = boxes[:, 7:10]

    # Generate canonical corners (8, 3)
    # x, y, z signs
    x = [1, 1, 1, 1, -1, -1, -1, -1]
    y = [1, 1, -1, -1, 1, 1, -1, -1]
    z = [1, -1, 1, -1, 1, -1, 1, -1]
    canonical_corners = np.array(list(zip(x, y, z)), dtype=boxes.dtype) * 0.5

    # Scale: (M, 1, 3) * (1, 8, 3) -> (M, 8, 3)
    scaled_corners = canonical_corners[None, :, :] * dims[:, None, :]

    # Transform
    rot_mats = R.from_quat(quats).as_matrix() # (M, 3, 3)
    # (M, 8, 3) @ (M, 3, 3)^T -> (M, 8, 3)
    rotated_corners = scaled_corners @ rot_mats.transpose(0, 2, 1)
    corners = rotated_corners + centers[:, None, :]

    # Flatten for evaluation
    M = boxes.shape[0]
    corners_flat = corners.reshape(M * 8, 3)

    # Evaluate
    mask_flat = eval_function(corners_flat)

    # Reshape and aggregate
    mask = mask_flat.reshape(M, 8)
    return np.sum(mask, axis=1) >= min_in_count

class Copy(BaseAugment):
    def __init__(self, keys_dict=None):
        self.keys_dict = keys_dict or {
            "xyz": "original_xyz",
            "label": "original_label",
        }

    def _process_dict(self, data: dict) -> dict:
        for src, dst in self.keys_dict.items():
            val = data[src]
            if isinstance(val, np.ndarray):
                data[dst] = val.copy()
            elif isinstance(val, torch.Tensor):
                data[dst] = val.clone().detach()
            else:
                data[dst] = copy.deepcopy(val)
        return data
    
    def __repr__(self):
        return f"{self.__class__.__name__}(keys_dict={self.keys_dict})"

class ToTensor(BaseAugment):
    def _process_dict(self, data):
        ndarray = np.ndarray
        issubdtype = np.issubdtype

        if isinstance(data, torch.Tensor) or isinstance(data, (str, bytes)) or isinstance(data, int):
            return data
        if isinstance(data, float):
            return torch.tensor(data, dtype=torch.float)

        # Numpy arrays
        if isinstance(data, ndarray):
            dtype = data.dtype
            if issubdtype(dtype, bool):
                return torch.from_numpy(data)
            elif issubdtype(dtype, np.integer):
                return torch.from_numpy(data).long()
            elif issubdtype(dtype, np.floating):
                return torch.from_numpy(data).float()
            else:
                raise TypeError(f"Unsupported numpy dtype: {dtype}")

        # Convert encapsulated properties in metadata classes
        if hasattr(data, "__dict__") and type(data).__name__ in ["DatasetMetadata", "LabelMetadata", "IgnoredFilter"]:
            for key, val in data.__dict__.items():
                if isinstance(val, (int, str, bytes, list, tuple)):
                    continue
                setattr(data, key, self._process_dict(val))
            return data

        # Recursion for containers
        if isinstance(data, Mapping):
            return {k: self._process_dict(v) for k, v in data.items()}
        if isinstance(data, Sequence):
            return [self._process_dict(item) for item in data]

        # For unsupported types, return as is
        return data

    def __repr__(self):
        return f"{self.__class__.__name__}()"
    
class NormalizeColor(BaseAugment):
    def _process_dict(self, data: dict) -> dict:
        color = data.get("color", None)
        if color is None:
            return data

        if not isinstance(color, np.ndarray):
            raise TypeError("'color' must be a numpy array")

        max_val = color.max()
        if max_val > 1:
            data["color"] = color.astype(np.float32) / 255.0
        return data
    
    def __repr__(self):
        return f"{self.__class__.__name__}()"


class NormalizeCoord(BaseAugment):
    def _process_dict(self, data: dict) -> dict:
        xyz = data.get("xyz", None)
        if xyz is None:
            return data

        if not isinstance(xyz, np.ndarray):
            raise TypeError("xyz must be a numpy array")

        centroid = xyz.mean(0)
        xyz -= centroid
        m = np.linalg.norm(xyz, axis=1).max()
        data["xyz"] = xyz / m

        box = data.get("box", None)
        if box is not None and len(box) > 0:
            box[:, 4:7] -= centroid
            box[:, 4:10] /= m
            data["box"] = box
        return data

    def __repr__(self):
        return f"{self.__class__.__name__}()"

class CenterShift(BaseAugment):
    def __init__(self, apply_z=True):
        self.apply_z = apply_z

    def _process_dict(self, data: dict) -> dict:
        xyz = data.get("xyz", None)
        if xyz is None:
            return data
        if not isinstance(xyz, np.ndarray):
            raise TypeError("xyz must be a numpy array.")

        mins = xyz.min(axis=0)
        maxs = xyz.max(axis=0)
        if self.apply_z:
            shift = [(mins[0] + maxs[0]) / 2,
                     (mins[1] + maxs[1]) / 2,
                     mins[2]]
        else:
            shift = [(mins[0] + maxs[0]) / 2,
                     (mins[1] + maxs[1]) / 2,
                     0]

        xyz -= np.asarray(shift, dtype=xyz.dtype)
        data["xyz"] = xyz

        box = data.get("box", None)
        if box is not None and len(box) > 0:
            box[:, 4:7] -= np.asarray(shift, dtype=box.dtype)
        return data
    
    def __repr__(self):
        return f"{self.__class__.__name__}(apply_z={self.apply_z})"

class RandomShift(BaseAugment):
    def __init__(self, shift=((-0.2, 0.2), (-0.2, 0.2), (0, 0))):
        self.shift = shift

    def _process_dict(self, data: dict) -> dict:
        xyz = data.get("xyz")
        if xyz is None:
            return data
        if not isinstance(xyz, np.ndarray):
            raise TypeError("xyz must be a numpy array.")

        low = np.array([s[0] for s in self.shift])
        high = np.array([s[1] for s in self.shift])
        shift_vals = np.random.uniform(low=low, high=high).astype(xyz.dtype)
        xyz += shift_vals
        data["xyz"] = xyz

        box = data.get("box", None)
        if box is not None and len(box) > 0:
            box[:, 4:7] += shift_vals
        return data

    def __repr__(self):
        return f"{self.__class__.__name__}(shift={self.shift})"

class IgnorePointsOutsideBoundary(BaseAugment):
    def __init__(self, min_bound=(-80, -80, -3), max_bound=(80, 80, 1)):
        self.pc_range_min = np.array(min_bound)
        self.pc_range_max = np.array(max_bound)
    
    def _process_dict(self, data: dict) -> dict:
        xyz = data.get("xyz")
        if xyz is None:
            return data

        mask = np.all((xyz >= self.pc_range_min) & (xyz <= self.pc_range_max), axis=1)
        label = data.get("label", None)
        if label is not None and label.shape[0] == xyz.shape[0]:
            label[~mask] = data["dataset_metadata"].labels.ignore_idx
            data["label"] = label

        box = data.get("box", None)
        if box is not None and len(box) > 0:
            def check_in_bounds(points: np.ndarray) -> np.ndarray:
                return np.all((points >= self.pc_range_min) & (points <= self.pc_range_max), axis=1)
            valid_mask = EvaluateCorners(box, check_in_bounds, min_in_count=4)
            data["box"] = box[valid_mask]
            box_instance = data.get("box_instance", None)
            if box_instance is not None:
                data['box_instance'] = box_instance[valid_mask]
        return data

    def __repr__(self):
        return f"{self.__class__.__name__}(min_bound={tuple(self.pc_range_min)}, max_bound={tuple(self.pc_range_max)})"
    
class IgnorePointsOutsideRange(BaseAugment):
    def __init__(self, max_range=-80.0, center=(0.0, 0.0, 0.0)):
        self.center = np.array(center)
        self.max_range = max_range
    
    def _process_dict(self, data: dict) -> dict:
        xyz = data.get("xyz")
        if xyz is None:
            return data

        mask = (np.linalg.norm(xyz - self.center, axis=1) <= self.max_range)
        label = data.get("label", None)
        if label is not None and label.shape[0] == xyz.shape[0]:
            label[~mask] = data["dataset_metadata"].labels.ignore_idx
            data["label"] = label

        box = data.get("box", None)
        if box is not None and len(box) > 0:
            def check_in_bounds(points: np.ndarray) -> np.ndarray:
                return np.linalg.norm(points - self.center, axis=1) <= self.max_range
            valid_mask = EvaluateCorners(box, check_in_bounds, min_in_count=4)
            data["box"] = box[valid_mask]
            box_instance = data.get("box_instance", None)
            if box_instance is not None:
                data['box_instance'] = box_instance[valid_mask]
        return data

    def __repr__(self):
        return f"{self.__class__.__name__}(center={tuple(self.center)}, max_range={self.max_range})"

class PointClip(BaseAugment):
    def __init__(self, min_bound=(-80, -80, -3), max_bound=(80, 80, 1)):
        self.pc_range_min = np.array(min_bound)
        self.pc_range_max = np.array(max_bound)
        self.label_augment = IgnorePointsOutsideBoundary(min_bound, max_bound)

    def _process_dict(self, data: dict) -> dict:
        xyz = data.get("xyz")
        if xyz is None:
            return data

        np.clip(xyz, self.pc_range_min, self.pc_range_max, out=xyz)
        data["xyz"] = xyz

        data = self.label_augment._process_dict(data)
        return data

class RandomDropout(BaseAugment):
    def __init__(self, dropout_ratio=0.2, dropout_application_ratio=0.5):
        self.dropout_ratio = dropout_ratio
        self.dropout_application_ratio = dropout_application_ratio

    def _process_dict(self, data: dict) -> dict:
        if random.random() >= self.dropout_application_ratio:
            return data

        xyz = data.get("xyz")
        if xyz is None:
            raise TypeError("xyz must be present to use RandomDropout.")
        N = xyz.shape[0]
        idx = np.random.choice(N, int(N * (1 - self.dropout_ratio)), replace=False)
        return self._extract_indices_from_dict(data, idx)

    def __repr__(self):
        return (f"{self.__class__.__name__}(dropout_ratio={self.dropout_ratio}, "
                f"dropout_application_ratio={self.dropout_application_ratio})")
    
class RandomRotate(BaseAugment):
    """
    Supports both target and range-based rotations.

    To use target angles, set target_angles to a list of angles (tuple of axis and angles in multiples of pi).
    Example:
        aug = RandomRotate(target_angles=(("z", (-1/2, 1/2, 0)), ("y", (0, 1/2))))
        out = aug({"xyz": xyz_points, "normal": normals})

    To use range-based rotations, set angle_ranges to a range of angles for each axis (tuple of axis and another tuple 
    of min and max in multiples of pi).
    Example:
        aug = RandomRotate(angle_ranges=(("z", (-1/2, 1/2)), ("y", (0, 1/2))))
        out = aug({"xyz": xyz_points, "normal": normals})
    """
    def __init__(self, angle_ranges=None, target_angles=None, center=None, p=1.0):
        self.angle_ranges = angle_ranges
        self.target_angles = target_angles
        self.center = center
        self.p = p

        assert (target_angles is None) ^ (angle_ranges is None), "Specify either angle_ranges or target_angles, not both."

    def _process_dict(self, data: dict) -> dict:
        if np.random.rand() > self.p:
            return data

        xyz = data.get("xyz", None)
        normal = data.get("normal", None)
        if xyz is None and normal is None:
            return data

        dtype = (xyz if xyz is not None else normal).dtype
        full_rot = np.eye(3, dtype=dtype)
        angles = self.target_angles if self.target_angles is not None else self.angle_ranges
        for axis, angle_range in angles:
            if self.target_angles is not None:
                angle = np.random.choice(angle_range) * np.pi
            else:
                angle = np.random.uniform(angle_range[0], angle_range[1]) * np.pi

            c, s = np.cos(angle), np.sin(angle)

            if axis == "x":
                rot = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=dtype)
            elif axis == "y":
                rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=dtype)
            elif axis == "z":
                rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=dtype)
            else:
                raise NotImplementedError(f"Unsupported rotation axis '{axis}'.")

            full_rot = rot @ full_rot

        if xyz is not None:
            if self.center is None:
                if data["dataset_metadata"].scan_type == ScanType.SINGLE:
                    center = np.zeros_like(xyz[0])
                else:
                    center = xyz.mean(axis=0)
            else:
                center = np.asarray(self.center, dtype=xyz.dtype)

            xyz -= center
            xyz = xyz @ full_rot.T
            xyz += center
            data["xyz"] = xyz

        if normal is not None:
            data["normal"] = normal @ full_rot.T

        box = data.get("box", None)
        if box is not None and len(box) > 0:
            box[:, 4:7] -= center
            box[:, 4:7] = box[:, 4:7] @ full_rot.T
            box[:, 4:7] += center

            # Update box orientations
            box_R = R.from_quat(box[:, :4]).as_matrix()
            box_R = full_rot @ box_R
            box[:, :4] = R.from_matrix(box_R).as_quat()

        return data

    def __repr__(self):
        return (f"{self.__class__.__name__}(angle_ranges={self.angle_ranges}, "
                f"target_angles={self.target_angles}, center={self.center}, p={self.p})")
    
class RandomScale(BaseAugment):
    def __init__(self, scale=[0.95, 1.05], anisotropic=False):
        self.scale = scale
        self.anisotropic = anisotropic

    def _process_dict(self, data: dict) -> dict:
        scale = np.random.uniform(self.scale[0], self.scale[1], 3 if self.anisotropic else 1)

        if "xyz" in data:
            data["xyz"] *= scale.astype(data["xyz"].dtype)
        
        box = data.get("box", None)
        if box is not None and len(box) > 0:
            box[:, 4:10] *= scale.astype(box.dtype)
        return data

    def __repr__(self):
        return f"{self.__class__.__name__}(scale={self.scale}, anisotropic={self.anisotropic})"

class RandomFlip(BaseAugment):
    def __init__(self, p=0.5):
        self.p = p

    def _process_dict(self, data: dict) -> dict:
        xyz = data.get("xyz", None)
        normal = data.get("normal", None)
        box = data.get("box", None)

        if xyz is None and normal is None and box is None:
            return data

        for axis in (0, 1):
            if np.random.rand() < self.p:
                if xyz is not None:
                    xyz[:, axis] *= -1.0
                if normal is not None:
                    normal[:, axis] *= -1.0

                if box is not None and len(box) > 0:
                    box[:, 4 + axis] *= -1.0
                    
                    # Flip orientation
                    r = R.from_quat(box[:, :4]).as_matrix()
                    r[:, axis, :] *= -1.0
                    r[:, :, 1] *= -1.0
                    box[:, :4] = R.from_matrix(r).as_quat().astype(box.dtype)

        # Technically we modified the arrays in place, but to be consistent:
        if xyz is not None:
            data["xyz"] = xyz
        if normal is not None:
            data["normal"] = normal
        if box is not None and len(box) > 0:
            data["box"] = box

        return data

    def __repr__(self):
        return f"{self.__class__.__name__}(p={self.p})"

class RandomJitter(BaseAugment):
    """
    Adds Gaussian noise to 'xyz' with standard deviation `sigma` and clamps
    the noise to [-clip, clip].
    """
    def __init__(self, sigma=0.01, clip=0.05):
        assert clip > 0, "`clip` must be positive."
        self.sigma = sigma
        self.clip = clip

    def _process_dict(self, data: dict) -> dict:
        xyz = data.get("xyz", None)
        if xyz is not None:
            # Generate jitter and clip
            jitter = np.random.randn(xyz.shape[0], 3) * self.sigma
            np.clip(jitter, -self.clip, self.clip, out=jitter)
            xyz += jitter
            data["xyz"] = xyz

        return data

    def __repr__(self):
        return f"{self.__class__.__name__}(sigma={self.sigma}, clip={self.clip})"
    
class ClipGaussianJitter(BaseAugment):
    """
    Adds multivariate Gaussian jitter to 'xyz', scaled by `scalar` and
    clipped to [-1, 1] (per component / standard deviation).
    Optionally stores the jitter in `data['jitter']`.
    """
    def __init__(self, scalar=0.02, store_jitter=False):
        self.scalar = scalar
        self.mean = np.zeros(3)
        self.cov = np.identity(3)
        self.quantile = 1.96  # 97.5% quantile for standard normal
        self.store_jitter = store_jitter

    def _process_dict(self, data: dict) -> dict:
        xyz = data.get("xyz", None)
        if xyz is not None:
            N = xyz.shape[0]
            jitter = np.random.multivariate_normal(self.mean, self.cov, N)
            jitter = np.clip(jitter / self.quantile, -1, 1) * self.scalar
            xyz += jitter
            data["xyz"] = xyz
            if self.store_jitter:
                data["jitter"] = jitter
        return data

    def __repr__(self):
        return (f"{self.__class__.__name__}(scalar={self.scalar}, "
                f"store_jitter={self.store_jitter})")

class ChromaticAutoContrast(BaseAugment):
    """
    Applies chromatic auto-contrast to 'color' with probability `p`.
    The contrast is optionally blended with original colors using `blend_factor`.
    """
    def __init__(self, p=0.2, blend_factor=None):
        self.p = p
        self.blend_factor = blend_factor

    def _process_dict(self, data: dict) -> dict:
        color = data.get("color", None)
        if color is None or np.random.rand() >= self.p:
            return data

        # Compute per-channel min and max
        lo = np.min(color, axis=0, keepdims=True)
        hi = np.max(color, axis=0, keepdims=True)
        limit = 255.0 if color.max() > 1.0 else 1.0
        scale = np.where(hi - lo > 0, limit / (hi - lo), 1.0)
        contrast_feat = (color[:, :3] - lo) * scale

        # Determine blend factor
        blend_factor = np.random.rand() if self.blend_factor is None else self.blend_factor

        # Apply blending in-place
        color[:, :3] = (1 - blend_factor) * color[:, :3] + blend_factor * contrast_feat
        data["color"] = color

        return data

    def __repr__(self):
        return f"{self.__class__.__name__}(p={self.p}, blend_factor={self.blend_factor})"
    
class ChromaticTranslation(BaseAugment):
    def __init__(self, p=0.95, ratio=0.05):
        self.p = p
        self.ratio = ratio

    def _process_dict(self, data: dict) -> dict:
        color = data.get("color", None)
        if color is None or np.random.rand() >= self.p:
            return data

        limit = 255.0 if color.max() > 1.0 else 1.0
        tr = (np.random.rand(1, 3) - 0.5) * limit * 2 * self.ratio
        color[:, :3] = np.clip(color[:, :3] + tr, 0, limit)
        data["color"] = color
        return data

    def __repr__(self):
        return f"{self.__class__.__name__}(p={self.p}, ratio={self.ratio})"
    
class ChromaticJitter(BaseAugment):
    def __init__(self, p=0.95, std=0.005):
        self.p = p
        self.std = std

    def _process_dict(self, data: dict) -> dict:
        color = data.get("color", None)
        if color is None or np.random.rand() >= self.p:
            return data

        limit = 255.0 if color.max() > 1.0 else 1.0
        noise = np.random.randn(color.shape[0], 3) * self.std * limit
        color[:, :3] = np.clip(color[:, :3] + noise, 0, limit)
        data["color"] = color

        return data

    def __repr__(self):
        return f"{self.__class__.__name__}(p={self.p}, std={self.std})"
    
class RandomColorGrayScale(BaseAugment):
    """
    Converts 'color' to grayscale with probability `p`.
    The output can have 1 or 3 channels (replicated grayscale).
    """
    def __init__(self, p: float, num_output_channels: int = 3):
        self.p = p
        if num_output_channels not in (1, 3):
            raise ValueError("num_output_channels should be either 1 or 3")
        self.num_output_channels = num_output_channels

    @staticmethod
    def rgb_to_grayscale(color: np.ndarray, num_output_channels: int = 1) -> np.ndarray:
        if color.shape[-1] < 3:
            raise TypeError(
                f"Input color should have at least 3 channels, found {color.shape[-1]}"
            )
        r, g, b = color[..., 0], color[..., 1], color[..., 2]
        gray = (0.2989 * r + 0.587 * g + 0.114 * b).astype(color.dtype)
        gray = np.expand_dims(gray, axis=-1)

        if num_output_channels == 3:
            gray = np.broadcast_to(gray, color.shape)
        return gray

    def _process_dict(self, data: dict) -> dict:
        color = data.get("color", None)
        if color is None or np.random.rand() >= self.p:
            return data

        data["color"] = self.rgb_to_grayscale(color, self.num_output_channels)
        return data

    def __repr__(self):
        return (f"{self.__class__.__name__}(p={self.p}, "
                f"num_output_channels={self.num_output_channels})")

class RandomColorJitter(BaseAugment):
    """
    Random color jitter for 3D point clouds.
    Supports brightness, contrast, saturation, and hue adjustments.
    Each adjustment applied independently with probability `p`.
    """
    def __init__(
        self,
        brightness: float = 0,
        contrast: float = 0,
        saturation: float = 0,
        hue: float = 0,
        p: float = 0.95,
    ):
        self.brightness = self._check_input(brightness, "brightness")
        self.contrast = self._check_input(contrast, "contrast")
        self.saturation = self._check_input(saturation, "saturation")
        self.hue = self._check_input(hue, "hue", center=0, bound=(-0.5, 0.5))
        self.p = p

    @staticmethod
    def _check_input(value, name, center=1, bound=(0, float("inf"))):
        if isinstance(value, numbers.Number):
            if value < 0:
                raise ValueError(f"{name} must be non-negative.")
            value = [center - float(value), center + float(value)]
            value[0] = max(value[0], 0.0)
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            if not bound[0] <= value[0] <= value[1] <= bound[1]:
                raise ValueError(f"{name} values should be within {bound}.")
        else:
            raise TypeError(f"{name} should be a number or a tuple/list of length 2.")
        if value[0] == value[1] == center:
            return None
        return value

    @staticmethod
    def blend(color1, color2, ratio, limit=255.0):
        ratio = float(ratio)
        return np.clip(ratio * color1 + (1 - ratio) * color2, 0, limit).astype(color1.dtype)

    @staticmethod
    def rgb2hsv(rgb):
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        maxc = np.max(rgb, axis=-1)
        minc = np.min(rgb, axis=-1)
        eqc = maxc == minc
        cr = maxc - minc
        s = cr / (np.ones_like(maxc) * eqc + maxc * (1 - eqc))
        cr_divisor = np.ones_like(maxc) * eqc + cr * (1 - eqc)
        rc = (maxc - r) / cr_divisor
        gc = (maxc - g) / cr_divisor
        bc = (maxc - b) / cr_divisor
        hr = (maxc == r) * (bc - gc)
        hg = ((maxc == g) & (maxc != r)) * (2.0 + rc - bc)
        hb = ((maxc != g) & (maxc != r)) * (4.0 + gc - rc)
        h = hr + hg + hb
        h = (h / 6.0 + 1.0) % 1.0
        return np.stack((h, s, maxc), axis=-1)

    @staticmethod
    def hsv2rgb(hsv):
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        i = np.floor(h * 6.0).astype(np.int32)
        f = (h * 6.0) - i
        i = i % 6
        p = np.clip(v * (1.0 - s), 0.0, 1.0)
        q = np.clip(v * (1.0 - s * f), 0.0, 1.0)
        t = np.clip(v * (1.0 - s * (1.0 - f)), 0.0, 1.0)
        a1 = np.stack((v, q, p, p, t, v), axis=-1)
        a2 = np.stack((t, v, v, q, p, p), axis=-1)
        a3 = np.stack((p, p, t, v, v, q), axis=-1)
        a4 = np.stack((a1, a2, a3), axis=-1)
        mask = np.expand_dims(i, axis=-1) == np.arange(6)
        return np.einsum("...na,...nab->...nb", mask.astype(hsv.dtype), a4)

    @staticmethod
    def rgb_to_grayscale(color):
        return RandomColorGrayScale.rgb_to_grayscale(color, 3)

    def adjust_brightness(self, color, factor, limit=255.0):
        return self.blend(color, np.zeros_like(color), factor, limit)

    def adjust_contrast(self, color, factor, limit=255.0):
        mean = np.mean(self.rgb_to_grayscale(color), axis=0)
        return self.blend(color, mean, factor, limit)

    def adjust_saturation(self, color, factor, limit=255.0):
        gray = self.rgb_to_grayscale(color)
        return self.blend(color, gray, factor, limit)

    def adjust_hue(self, color, factor, limit=255.0):
        hsv = self.rgb2hsv(color / limit)
        hsv[..., 0] = (hsv[..., 0] + factor) % 1.0
        color_hue_adj = (self.hsv2rgb(hsv) * limit).astype(color.dtype)
        return color_hue_adj

    def _process_dict(self, data: dict) -> dict:
        color = data.get("color", None)
        if color is None:
            return data

        limit = 255.0 if color.max() > 1.0 else 1.0

        fn_idx = np.random.permutation(4)
        brightness_factor = (
            np.random.uniform(self.brightness[0], self.brightness[1])
            if self.brightness is not None
            else None
        )
        contrast_factor = (
            np.random.uniform(self.contrast[0], self.contrast[1])
            if self.contrast is not None
            else None
        )
        saturation_factor = (
            np.random.uniform(self.saturation[0], self.saturation[1])
            if self.saturation is not None
            else None
        )
        hue_factor = (
            np.random.uniform(self.hue[0], self.hue[1]) if self.hue is not None else None
        )

        for fn_id in fn_idx:
            if fn_id == 0 and brightness_factor is not None and np.random.rand() < self.p:
                color = self.adjust_brightness(color, brightness_factor, limit)
            elif fn_id == 1 and contrast_factor is not None and np.random.rand() < self.p:
                color = self.adjust_contrast(color, contrast_factor, limit)
            elif fn_id == 2 and saturation_factor is not None and np.random.rand() < self.p:
                color = self.adjust_saturation(color, saturation_factor, limit)
            elif fn_id == 3 and hue_factor is not None and np.random.rand() < self.p:
                color = self.adjust_hue(color, hue_factor, limit)

        data["color"] = color
        return data

    def __repr__(self):
        return (f"{self.__class__.__name__}(brightness={self.brightness}, "
                f"contrast={self.contrast}, saturation={self.saturation}, "
                f"hue={self.hue}, p={self.p})")

class RandomColorDrop(BaseAugment):
    def __init__(self, p=0.2, color_augment=0.0):
        self.p = p
        self.color_augment = color_augment

    def _process_dict(self, data: dict) -> dict:
        color = data.get("color", None)

        if color is None or np.random.rand() >= self.p:
            return data

        color *= self.color_augment
        data["color"] = color

        return data

    def __repr__(self):
        return f"RandomColorDrop(color_augment={self.color_augment}, p={self.p})"
    
class ElasticDistortion(BaseAugment):
    """
    Apply elastic distortion to point coordinates.

    Args:
        distortion_params: List of [granularity, magnitude] pairs.
        p: Probability of applying the distortion.
    """
    def __init__(self, distortion_params=None, p=0.95):
        self.distortion_params = (
            [[0.2, 0.4], [0.8, 1.6]]
            if distortion_params is None else distortion_params
        )
        self.p = p

    @staticmethod
    def elastic_distortion(xyz, granularity, magnitude):
        """
        Elastic distortion adapted to sparse point clouds.

        Args:
            xyz: (N, 3) array of float32/float64
            granularity: grid cell size
            magnitude: multiplier for distortion
        """
        xyz = xyz.astype(np.float32, copy=False)

        blur = np.ones((3, 1, 1, 1), dtype=np.float32) / 3
        xyz_min = xyz.min(0)

        # Noise grid dimensions
        noise_dim = ((xyz - xyz_min).max(0) // granularity).astype(int) + 3
        noise = np.random.randn(*noise_dim, 3).astype(np.float32)

        # Smooth noise
        for _ in range(2):
            noise = scipy.ndimage.convolve(noise, blur, mode="constant", cval=0)
            noise = scipy.ndimage.convolve(noise, blur.transpose(1, 0, 2, 3), mode="constant", cval=0)
            noise = scipy.ndimage.convolve(noise, blur.transpose(1, 2, 0, 3), mode="constant", cval=0)

        # Prepare interpolation grid
        grid_axes = [
            np.linspace(d_min, d_max, dim)
            for d_min, d_max, dim in zip(
                xyz_min - granularity,
                xyz_min + granularity * (noise_dim - 2),
                noise_dim,
            )
        ]

        interp = scipy.interpolate.RegularGridInterpolator(
            grid_axes, noise, bounds_error=False, fill_value=0
        )

        # Apply distortions
        xyz += interp(xyz) * magnitude
        return xyz

    def _process_dict(self, data: dict) -> dict:
        xyz = data.get("xyz", None)

        if "box" in data:
            print("Warning: ElasticDistortion does not modify bounding boxes.")

        if xyz is None or np.random.rand() >= self.p:
            return data

        for granularity, magnitude in self.distortion_params:
            xyz = self.elastic_distortion(xyz, granularity, magnitude)

        data["xyz"] = xyz
        return data

    def __repr__(self):
        return f"ElasticDistortion(params={self.distortion_params}, p={self.p})"
    
class GridSample(BaseAugment):
    def __init__(
        self,
        grid_size=0.05,
        hash_type="fnv",
        mode="train",
        return_inverse=False,
        return_grid_coord=False,
        return_min_coord=False,
        return_displacement=False,
        project_displacement=False,
    ):
        self.grid_size = grid_size

        if hash_type == "fnv":
            self.hash_fn = self._fnv_hash_vec
        else:
            self.hash_fn = self._ravel_hash_vec

        assert mode in ("train", "test")
        self.mode = mode

        self.return_inverse = return_inverse
        self.return_grid_coord = return_grid_coord
        self.return_min_coord = return_min_coord
        self.return_displacement = return_displacement
        self.project_displacement = project_displacement

    def _process_dict(self, data):
        xyz = data.get("xyz", None)
        
        if xyz is None:
            return data
        
        gs_arr = np.array(self.grid_size)

        # Scaled + grid coords
        scaled = xyz / gs_arr
        grid = scaled.astype(int)
        min_coord = grid.min(0)
        grid -= min_coord
        scaled -= min_coord
        min_coord = min_coord * gs_arr

        # Hash + grouping by voxel
        key = self.hash_fn(grid)
        idx_sort = np.argsort(key)
        key_sort = key[idx_sort]
        _, inverse, count = np.unique(key_sort, return_inverse=True, return_counts=True)

        if self.mode == "train":
            return self._train_mode(data, scaled, grid, idx_sort, inverse, count, min_coord)
        else:
            return self._test_mode(data, scaled, grid, idx_sort, inverse, count, min_coord)

    def _train_mode(self, data, scaled, grid, idx_sort, inverse, count, min_coord):
        # Random index per voxel
        idx_unique = idx_sort[
            np.cumsum(np.insert(count, 0, 0)[:-1]) + 
            np.random.randint(0, count.max(), count.size) % count
        ]

        # Subsample all fields
        data = self._extract_indices_from_dict(data, idx_unique)

        # Optional outputs:
        if self.return_inverse:
            inv = np.zeros_like(inverse)
            inv[idx_sort] = inverse
            data["inverse"] = inv.reshape(-1, 1)

        if self.return_grid_coord:
            data["grid_coord"] = grid[idx_unique]

        if self.return_min_coord:
            data["min_coord"] = min_coord.reshape(1, 3)

        if self.return_displacement:
            disp = scaled - grid - 0.5
            if self.project_displacement:
                disp = np.sum(disp * data["normal"], axis=-1, keepdims=True)
            data["displacement"] = disp[idx_unique]
        
        data["grid_size"] = self.grid_size
        
        return data

    def _test_mode(self, data, scaled, grid, idx_sort, inverse, count, min_coord):
        outputs = []
        cmax = count.max()
        base = np.cumsum(np.insert(count, 0, 0)[:-1])

        for i in range(cmax):
            idx_part = idx_sort[base + (i % count)]
            part = self._extract_indices_from_dict(data, idx_part, duplicate=True)
            part["index"] = idx_part

            if self.return_inverse:
                inv = np.zeros_like(inverse)
                inv[idx_sort] = inverse
                part["inverse"] = inv.reshape(-1, 1)

            if self.return_grid_coord:
                part["grid_coord"] = grid[idx_part]

            if self.return_min_coord:
                part["min_coord"] = min_coord.reshape(1, 3)

            if self.return_displacement:
                disp = scaled - grid - 0.5
                if self.project_displacement:
                    disp = np.sum(disp * data["normal"], axis=-1, keepdims=True)
                part["displacement"] = disp[idx_part]

            outputs.append(part)

        return outputs

    @staticmethod
    def _ravel_hash_vec(arr):
        """
        Ravel the coordinates after subtracting the min coordinates.
        """
        assert arr.ndim == 2
        arr = arr.copy()
        arr -= arr.min(0)
        arr_u = arr.astype(np.uint64, copy=False)

        arr_max = arr_u.max(0).astype(np.uint64) + 1
        keys = np.zeros(arr.shape[0], dtype=np.uint64)

        # Fortran-style mixed radix
        for j in range(arr_u.shape[1] - 1):
            keys += arr_u[:, j]
            keys *= arr_max[j + 1]
        keys += arr_u[:, -1]
        return keys

    @staticmethod
    def _fnv_hash_vec(arr):
        """
        FNV64-1A hash.
        """
        assert arr.ndim == 2
        arr_u = arr.astype(np.uint64, copy=False)
        out = np.full(arr.shape[0], np.uint64(14695981039346656037), dtype=np.uint64)
        for j in range(arr_u.shape[1]):
            out *= np.uint64(1099511628211)
            out ^= arr_u[:, j]
        return out

    def __repr__(self):
        return (
            f"GridSample(grid_size={self.grid_size}, mode='{self.mode}', "
            f"return_inverse={self.return_inverse}, return_grid_coord={self.return_grid_coord}, "
            f"return_min_coord={self.return_min_coord}, return_displacement={self.return_displacement}, "
            f"project_displacement={self.project_displacement}, hash_fn='{self.hash_fn.__name__}')"
        )

class FovCrop(BaseAugment):
    def __init__(self, fov_degree=90, axis=(1, 0, 0)):
        if (isinstance(fov_degree, (list, tuple)) and len(axis) == 2):
            self.horiz_fov = np.deg2rad(fov_degree[0]) / 2
            self.vert_fov = np.deg2rad(fov_degree[1]) / 2 
        elif (isinstance(fov_degree, (float, int))):
            self.horiz_fov = np.deg2rad(fov_degree) / 2
            self.vert_fov = np.deg2rad(90.0)
        self.axis = np.asarray(axis, dtype=np.float32).reshape(3, 1)
        self.axis /= np.linalg.norm(self.axis)
    
    def _process_dict(self, data: dict) -> dict:
        xyz = data.get("xyz", None)
        if xyz is None:
            return data

        forward = self.axis
        up = np.array([0, 0, 1], dtype=np.float32).reshape(3, 1)
        right = np.cross(forward.flatten(), up.flatten()).reshape(3, 1)
        right /= np.linalg.norm(right)

        local_x = xyz @ forward
        local_y = xyz @ right
        local_z = xyz @ up

        horiz_angles = np.arctan2(local_y, local_x)
        vert_angles = np.arctan2(local_z, local_x)

        mask = (np.abs(horiz_angles) <= self.horiz_fov) & (np.abs(vert_angles) <= self.vert_fov)
        data = self._extract_mask_from_dict(data, mask.flatten())
        boxes = data.get("box", None)
        if boxes is not None and len(boxes) > 0:
            def check_in_fov(points: np.ndarray) -> np.ndarray:
                lx = points @ forward
                ly = points @ right
                lz = points @ up
                ah = np.arctan2(ly, lx)
                av = np.arctan2(lz, lx)
                return (np.abs(ah) <= self.horiz_fov) & (np.abs(av) <= self.vert_fov)
            valid_mask = EvaluateCorners(boxes, check_in_fov, min_in_count=4)
            data["box"] = boxes[valid_mask]
            box_instance = data.get("box_instance", None)
            if box_instance is not None:
                data['box_instance'] = box_instance[valid_mask]
        return data
    def __repr__(self):
        return (f"{self.__class__.__name__}(fov_degree=({np.rad2deg(self.horiz_fov*2)}, "
                f"{np.rad2deg(self.vert_fov*2)}), axis={self.axis.flatten().tolist()})")
class SphereCrop(BaseAugment):
    def __init__(self, point_max=80000, sample_rate=None, mode="random"):
        assert mode in ["random", "center"], "mode must be 'random' or 'center'"
        self.point_max = point_max
        self.sample_rate = sample_rate
        self.mode = mode

    def _process_dict(self, data: dict) -> dict:
        xyz = data.get("xyz", None)
        if xyz is None:
            return data

        N = xyz.shape[0]
        point_max = int(self.sample_rate * N) if self.sample_rate is not None else self.point_max
        if N > point_max:
            if self.mode == "random":
                center = xyz[np.random.randint(N)]
            elif self.mode == "center":
                center = xyz[N // 2]

            # Compute distances squared and get indices of nearest points
            d2 = np.sum((xyz - center) ** 2, axis=1)
            idx_crop = np.argpartition(d2, point_max - 1)[:point_max]
            max_dist = d2[idx_crop[-1]]

            data = self._extract_indices_from_dict(data, idx_crop)

            boxes = data.get("box", None)
            if boxes is not None and len(boxes) > 0:
                def check_in_bounds(points: np.ndarray) -> np.ndarray:
                    return np.sum((points - center) ** 2, axis=1) <= max_dist
                valid_mask = EvaluateCorners(boxes, check_in_bounds, min_in_count=4)
                data["box"] = boxes[valid_mask]
                box_instance = data.get("box_instance", None)
                if box_instance is not None:
                    data['box_instance'] = box_instance[valid_mask]
        return data

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(point_max={self.point_max}, "
            f"sample_rate={self.sample_rate}, mode='{self.mode}')"
        )

class ShufflePoint(BaseAugment):
    """Randomly shuffles points in 'xyz' (and other corresponding arrays) in-place."""
    def _process_dict(self, data: dict) -> dict:
        xyz = data.get("xyz", None)
        if xyz is None:
            return data
        
        indices = np.arange(xyz.shape[0])
        np.random.shuffle(indices)
        return self._extract_indices_from_dict(data, indices)

    def __repr__(self):
        return "ShufflePoint()"
    
class Compose(BaseAugment):
    def __init__(self, transforms):
        self.transforms = transforms

    def _process_dict(self, data: dict) -> dict:
        for t in self.transforms:
            data = t(data)
        return data

    def __repr__(self):
        t_names = [t.__class__.__name__ for t in self.transforms]
        return f"Compose(transforms={t_names})"
    
class HistogramEqualization(BaseAugment):
    def __init__(self,
        lower_cutoff: Union[float, tuple[float, float]] = 0.02,
        upper_cutoff: Union[float, tuple[float, float]] = 0.95,
        target_fields: list[str] = ["intensity", "ambient"],
        distance_comp: list[bool] = None,
        alpha: float = 0.01,
        bins: int = 1000
    ):
        self.lower_cutoff = self._check_range(lower_cutoff)
        self.upper_cutoff = self._check_range(upper_cutoff)
        self.alpha = alpha
        self.bins = bins

        self.target_fields = target_fields
        self.distance_comp = [False] * len(target_fields) if distance_comp is None else distance_comp
        assert len(self.distance_comp) == len(self.target_fields), "distance_comp must match target_fields length"

    def _process_dict(self, data: dict) -> dict:
        if any(self.distance_comp):
            if "xyz" not in data:
                raise ValueError("xyz must be present in data when using distance compensation.")
            else:
                xyz = data["xyz"]
                depth_sq = np.sum(xyz ** 2, axis=1).reshape(-1, 1)
        
        for i, field in enumerate(self.target_fields):
            val = data.get(field, None)
            if val is None:
                continue
            
            if isinstance(self.lower_cutoff, float):
                lower_cutoff = self.lower_cutoff
            else:
                lower_cutoff = np.random.uniform(*self.lower_cutoff)
            
            if isinstance(self.upper_cutoff, float):
                upper_cutoff = self.upper_cutoff
            else:
                upper_cutoff = np.random.uniform(*self.upper_cutoff)

            N = val.shape[0]
            normalized = self.alpha * val * depth_sq if self.distance_comp[i] else val
            left_idx = int(round(lower_cutoff * (N - 1)))
            right_idx = int(round(upper_cutoff * (N - 1)))
            min_val = np.partition(normalized, left_idx, axis=None)[left_idx]
            max_val = np.partition(normalized, right_idx, axis=None)[right_idx]
            val_range = max_val - min_val
            normalized = (np.clip(normalized, min_val, max_val) - min_val) / val_range

            # Histogram equalization
            hist, bin_edges = np.histogram(normalized, bins=self.bins, range=(0, 1), density=True)
            cdf = hist.cumsum()
            cdf /= cdf[-1]
            data[field] = np.interp(normalized, bin_edges[:-1], cdf).astype(val.dtype, copy=False).reshape(val.shape)

        return data
    
    def _check_range(self, value):
        if isinstance(value, numbers.Number):
            if value < 0 or value > 1:
                raise ValueError("Cutoff values must be in [0, 1].")
            return float(value)
        elif isinstance(value, (tuple, list)):
            if len(value) != 2:
                raise ValueError("Cutoff range must be a tuple/list of length 2.")
            if not (0 <= value[0] <= value[1] <= 1):
                raise ValueError("Cutoff range values must be in [0, 1] and min <= max.")
            return [float(value[0]), float(value[1])]
        else:
            raise TypeError("Cutoff must be a number or a tuple/list of length 2.")

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"lower_cutoff={self.lower_cutoff}, "
            f"upper_cutoff={self.upper_cutoff}, "
            f"target_fields={self.target_fields}, "
            f"distance_comp={self.distance_comp}, "
            f"alpha={self.alpha}, bins={self.bins})"
        )

class FilterBoxesBelowCount(BaseAugment):
    def __init__(self, min_count=5):
        self.min_count = min_count

    def _process_dict(self, data: dict) -> dict:
        boxes = data.get("box", None)
        xyz = data.get("xyz", None)
        if boxes is None or xyz is None or len(boxes) == 0 or len(xyz) == 0:
            return data

        quats = boxes[:, :4]
        centers = boxes[:, 4:7]
        half_sizes = boxes[:, 7:10] / 2
        rot_mats = R.from_quat(quats).as_matrix() # Shape (M, 3, 3)

        valid_mask = np.zeros(len(boxes), dtype=bool)
        for i in range(len(boxes)):
            centered_pts = xyz - centers[i]
            rel_pts_rot = centered_pts @ rot_mats[i]
            in_box_mask = np.all(np.abs(rel_pts_rot) <= half_sizes[i], axis=1)

            if np.sum(in_box_mask) >= self.min_count:
                valid_mask[i] = True
        data["box"] = boxes[valid_mask]
        box_instance = data.get("box_instance", None)
        if box_instance is not None:
            data['box_instance'] = box_instance[valid_mask]
        return data
    def __repr__(self):
        return f"{self.__class__.__name__}(min_count={self.min_count})"

class FilterIgnoredBoxes(BaseAugment):
    def _process_dict(self, data: dict) -> dict:
        boxes = data.get("box", None)
        if boxes is None or len(boxes) == 0:
            return data

        labels = boxes[:, 10].astype(int)

        if "box_ignored_idx" in data:
            valid_mask = ~np.isin(labels, data["box_ignored_idx"])
            data["box"] = boxes[valid_mask]
            box_instance = data.get("box_instance", None)
            if box_instance is not None:
                data['box_instance'] = box_instance[valid_mask]
        return data
    def __repr__(self):
        return f"{self.__class__.__name__}()"

class GenerateBoxes(BaseAugment):
    """
    Generate bounding boxes (one per instance) from a point cloud during the augmentation pipeline.
    
    Args:
        ignore_labels (Optional[List[int]]): List of semantic labels (in input index space) to skip. 
            If None, automatically extracts the ignored input indices using `data["dataset_metadata"]`.
        replace_if_exists (bool): If True, compute new boxes even if `data["box"]` already exists. 
            If False, skips computation if valid boxes are present.
        align_yaw (bool): If True, compute a rotated (yaw-aligned) box in the XY plane using 2D PCA 
            and a small grid search to minimize area. If False, compute axis-aligned XY boxes.
        orient_floor_upright (bool): If True, rotates the point cloud beforehand so the dominant floor
            plane normal aligns with +Z, computes the boxes, then rotates them back.
        floor_index (Optional[int]): Required when `orient_floor_upright` is True. The semantic 
            label (in input index space) used to identify floor points for estimating the plane.
    """
    def __init__(self,
                 ignore_labels: Optional[List[int]] = None,
                 replace_if_exists: bool = False,
                 align_yaw: bool = True,
                 orient_floor_upright: bool = False,
                 floor_index: Optional[int] = None):
        self.ignore_labels = ignore_labels
        self.replace_if_exists = replace_if_exists
        self.align_yaw = align_yaw
        self.orient_floor_upright = orient_floor_upright
        self.floor_index = floor_index

        from UniMD3D.preprocessing.generate_boxes import generate_bounding_boxes
        self.generate_bounding_boxes = generate_bounding_boxes

    def _process_dict(self, data: dict) -> dict:
        boxes = data.get("box", None)
        if not self.replace_if_exists and boxes is not None and len(boxes) > 0:
            return data

        xyz = data.get("xyz", None)
        instances = data.get("instance", None)
        semantic = data.get("label", None)
        
        if xyz is None or instances is None or semantic is None:
            return data
        
        if self.ignore_labels is None:
            assert("dataset_metadata" in data)
            md = data["dataset_metadata"]
            if md.detection_filter is not None:
                ignore_labels = md.labels.internal_idx_to_input_idx[md.detection_filter.ignore_indices].tolist()
            else:
                ignore_labels = [md.labels.internal_idx_to_input_idx[md.labels.ignore_idx]]
        else:
            ignore_labels = self.ignore_labels

        boxes, box_instances = self.generate_bounding_boxes(
            xyz=xyz,
            instances=instances,
            semantic=semantic,
            ignore_labels=ignore_labels,
            align_yaw=self.align_yaw,
            orient_floor_upright=self.orient_floor_upright,
            floor_index=self.floor_index
        )
        
        data["box"] = boxes
        data["box_instance"] = box_instances
        return data

    def __repr__(self):
        return (f"{self.__class__.__name__}(ignore_labels={self.ignore_labels}, "
                f"replace_if_exists={self.replace_if_exists}, align_yaw={self.align_yaw}, "
                f"orient_floor_upright={self.orient_floor_upright}, floor_index={self.floor_index})")
