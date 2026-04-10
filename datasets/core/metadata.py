from dataclasses import dataclass
from typing import Dict, List, Optional, Union
import numpy as np
from enum import Enum
import torch, copy
from UniMD3D.models.clip.clip import tokenize
from UniMD3D.models.clip.clip_model_registry import get_clip_model

class ScanType(Enum):
    """Enumeration for different scan types."""
    SINGLE = "single"
    MULTI = "multi"
    SAMPLED = "sampled"
    
class TaskType(Enum):
    """Enumeration for different task types."""
    CLASSIFICATION = "classification"
    SEGMENTATION = "segmentation"
    DETECTION = "detection" # 7-DOF bounding boxes (x, y, z, w, l, h, yaw)
    DETECTION_AXIS_ALIGNED = "detection_axis_aligned" # 6-DOF bounding boxes (x, y, z, dx, dy, dz)

SCAN_TYPE_TO_IDX = {s: i for i, s in enumerate(ScanType)}
IDX_TO_SCAN_TYPE = {i: s for s, i in SCAN_TYPE_TO_IDX.items()}

TASK_TYPE_TO_IDX = {s: i for i, s in enumerate(TaskType)}
IDX_TO_TASK_TYPE = {i: s for s, i in TASK_TYPE_TO_IDX.items()}

@dataclass
class LabelMetadata:
    """
    Lightweight container holding label information, such as label names, label embeddings, and mappings between index spaces.

    There are 3 types of index spaces used in UniMD3D:
    1. Input index space: The index space used in the raw dataset (e.g., KITTI uses 0 for "car", 1 for "pedestrian", etc.)
    2. Reduced index space: The reduced index space assigns a unique index (lowest input index) to each class (removes dupes).
       For examples, if the input index space is {0: "car", 1: "pedestrian", 2: "car"}, then the reduced index space is {0: "car", 1: "pedestrian"}.
    3. Internal index space: The internal index space is non-negative, contiguous, and assigns a unique index to each class (removes dupes).
       This index space is used for internal indexing during training / inference and is used to index into names and label embeddings.
    """
    names: List[str] # Sorted list of unique class names in the dataset (excludes "ignored")
    embeddings: np.ndarray # Linguistic embeddings for each class name
    length: int # Number of unique classes / label embeddings(excludes "ignored")
    ignore_idx: int # Label index to ignore in loss calculation
    input_idx_to_name: Dict[int, str] # Mapping from input index to sorted name (includes "ignored")
    name_to_input_idx: Dict[str, int] # Mapping from class name to input index (includes "ignored")
    input_idx_to_reduced_idx: Dict[int, int] # Mapping from input index to reduced index (removes dupes)
    input_idx_to_internal_idx: np.ndarray # Mapping from input index to internal index
    internal_idx_to_input_idx: np.ndarray # Mapping from internal index to input index

    # # CLIP model used to encode text and shared by all instances
    clip_model = None 
    
    def __init__(self,
            input_idx_to_name: Dict[int, str],
            name_to_input_idx: Dict[str, int] = None,
            clip_model_name: str = "ViT-B/16"):

        self.input_idx_to_name = input_idx_to_name
        
        # Unique valid class names sorted alphabetically
        self.names = [name for name in sorted(set(input_idx_to_name.values())) if name != "ignored"]
        self.length = len(self.names)
        self.ignore_idx = self.length

        # Create or assign reverse mapping
        if name_to_input_idx is None:
            self.name_to_input_idx = {}
            for idx, cname in self.input_idx_to_name.items():
                if cname not in self.name_to_input_idx:
                    self.name_to_input_idx[cname] = idx
        else:
            self.name_to_input_idx = name_to_input_idx

        # Add "ignored" class to name_to_input_idx and input_idx_to_name
        if "ignored" not in self.name_to_input_idx:
            assert(self.input_idx_to_name is not None)
            max_idx = max(self.input_idx_to_name.keys())
            ignored_input_idx = max_idx + 1
            self.name_to_input_idx["ignored"] = ignored_input_idx
            self.input_idx_to_name[ignored_input_idx] = "ignored"
        
        # Compute input_idx_to_reduced_idx
        self.input_idx_to_reduced_idx = {k: self.name_to_input_idx[v] for k, v in self.input_idx_to_name.items()}

        # Compute name_to_internal_idx mapping (used to compute input_idx_to_internal_idx and internal_idx_to_input_idx)
        name_to_internal_idx = {name: i for i, name in enumerate(self.names)}
        name_to_internal_idx["ignored"] = self.ignore_idx

        # Compute input_idx_to_internal_idx
        max_input_idx = max(self.input_idx_to_name.keys())
        forward_map = [self.ignore_idx] * (max_input_idx + 1)
        for idx, cname in self.input_idx_to_name.items():
            if idx < 0:
                raise ValueError(f"Invalid (negative) class index: {idx}")
            forward_map[idx] = name_to_internal_idx[cname]
        self.input_idx_to_internal_idx = np.array(forward_map, dtype=np.int32)

        # Compute internal_idx_to_input_idx
        reverse_map = [self.name_to_input_idx[self.names[i]] for i in range(self.length)]
        reverse_map.append(self.name_to_input_idx["ignored"])
        self.internal_idx_to_input_idx = np.array(reverse_map, dtype=np.int32)

        # Compute label embeddings
        if LabelMetadata.clip_model is None:
            LabelMetadata.clip_model = get_clip_model(clip_model_name)
        self.embeddings = self._encode_label_names()

    @torch.no_grad()
    def _encode_label_names(self):
        """Generates CLIP embeddings for each label name."""
        texts = list(self.names)
        texts = [s.lower().translate(str.maketrans('-_.', '   ')) for s in texts]
        tokens = tokenize(texts)
        embeddings = LabelMetadata.clip_model.encode_text(tokens)
        return embeddings
            
    def to_device(self, device: Union[str, torch.device]):
        """Moves any tensor fields in this container to the specified device."""
        for key, value in self.__dict__.items():
            if isinstance(value, torch.Tensor):
                setattr(self, key, value.to(device))
        return self

    @torch.no_grad()
    def to_internal_idx(self, input_indices):
        if isinstance(input_indices, torch.Tensor):
            in_indices = self.input_idx_to_internal_idx[input_indices.clamp(min=0)]
            in_indices[input_indices < 0] = self.ignore_idx
            return in_indices
        else:
            in_indices = self.input_idx_to_internal_idx[np.maximum(input_indices, 0)]
            in_indices[input_indices < 0] = self.ignore_idx
            return in_indices

    def __repr__(self):
        return (
            f"LabelMetadata("
            f"length={self.length}, "
            f"ignore_idx={self.ignore_idx}, "
            f"names={self.names}, "
            f"input_idx_to_name={self.input_idx_to_name}, "
            f"name_to_input_idx={self.name_to_input_idx}, "
            f"input_idx_to_reduced_idx={self.input_idx_to_reduced_idx}, "
            f"input_idx_to_internal_idx={self.input_idx_to_internal_idx}, "
            f"internal_idx_to_input_idx={self.internal_idx_to_input_idx})"
        )

@dataclass
class DatasetMetadata:
    """
    Lightweight container describing the structure and semantics of a dataset.
    Each dataset (e.g., KITTI, nuScenes, SemanticKITTI) should define its own instance.
    """
    name: str # Name of the dataset
    scan_type: ScanType # Type of scan view (SINGLE, MULTI, SAMPLED)
    scan_type_idx: np.ndarray # Array of length 1 containing the integer index of the scan type
    task_type: Union[TaskType, List[TaskType]] # Type of task (CLASSIFICATION, SEGMENTATION, DETECTION, DETECTION_AXIS_ALIGNED)
    task_type_idx: np.ndarray # Array containing integer indices for each supported task type
    labels: LabelMetadata # Metadata pertaining to label names and index mappings
    semantic_filter: Optional['IgnoredFilter'] # Optional filter for semantic segmentation ignoring specific input indices
    detection_filter: Optional['IgnoredFilter'] # Optional filter for detection ignoring specific input indices
    field_dims: Dict[str, int] # Mapping of field names to their dimensionalities

    @dataclass
    class IgnoredFilter:
        """
        Contains the necessary information to perform additional filtering of ignored labels. 

        Attributes:
            ignore_indices (np.ndarray): Array of internal indices that are marked as ignored.
            valid_mask (np.ndarray): Boolean mask of shape (labels.length + 1,) where True indicates a valid 
                class in internal index space.
            forward_map (np.ndarray): Mapping from internal indices to a new contiguous index space, 
                where all ignored classes map to the same (new) ignore index.
            ignore_idx (int): New ignore index for the forward map, guaranteed to be at the end.
            length (int): Number of valid classes (excluding the ignore index).
        """
        ignore_indices: np.ndarray
        valid_mask: np.ndarray
        forward_map: np.ndarray
        ignore_idx: int
        length: int

        def __init__(self, ignore_input_indices: Optional[List[int]], labels: LabelMetadata):
            """
            Computes the ignore indices set, the valid internal indices mask, and the forward mapping from a set
            of input indices.
            
            Example:
                Assume internal indices are `[0, 1, 2, 3, 4, 5]`, input indices map one-to-one to internal indices, and
                `5` is the default ignore index.
                If the provided ignore indices are `[1, 2]`, then:
                - `ignore_indices` = `[1, 2, 5]` (we append `labels.ignore_idx`)
                - `valid_mask` = `[True, False, False, True, True, False]`
                - `forward_map` = `[0, 3, 3, 1, 2, 3]` (note that `3` becomes the new ignore index here)
            """
            if ignore_input_indices is None:
                self.ignore_idx = labels.ignore_idx
                self.ignore_indices = np.array([labels.ignore_idx], dtype=np.int32)
                self.valid_mask = np.ones(labels.length + 1, dtype=bool)
                self.forward_map = np.arange(labels.length + 1, dtype=np.int32)
                self.length = labels.length
            else:
                ignored_internal_indices = labels.to_internal_idx(np.array(ignore_input_indices, dtype=np.int32)).tolist()
                ignored_internal_indices.append(labels.ignore_idx)
                self.ignore_indices = np.unique(ignored_internal_indices)

                self.valid_mask = np.ones(labels.length + 1, dtype=bool)
                self.valid_mask[self.ignore_indices] = False

                self.forward_map = np.full(self.valid_mask.shape, -1, dtype=np.int32)
                num_valid_classes = self.valid_mask.sum()
                self.forward_map[self.valid_mask] = np.arange(num_valid_classes)
                
                self.ignore_idx = num_valid_classes
                self.forward_map[~self.valid_mask] = self.ignore_idx
                self.length = num_valid_classes

        def to_device(self, device: Union[str, torch.device]):
            """Moves any tensor fields in this filter to the specified device."""
            for key, value in self.__dict__.items():
                if isinstance(value, torch.Tensor):
                    setattr(self, key, value.to(device))
            return self

        def __repr__(self):
            return (
                f"DatasetMetadata.IgnoredFilter("
                f"ignore_indices={self.ignore_indices}, "
                f"valid_mask={self.valid_mask}, "
                f"forward_map={self.forward_map}, "
                f"ignore_idx={self.ignore_idx}, "
                f"length={self.length})"
            )

    def __init__(self, 
            name: str, 
            input_idx_to_name: Dict[int, str], 
            field_dims: Dict[str, int], 
            scan_type: ScanType,
            task_type: Union[TaskType, List[TaskType]],
            name_to_input_idx: Dict[str, int] = None,
            semantic_ignore_overide: List[int] = None,
            detection_ignore_overide: List[int] = None,
            clip_model_name: str = "ViT-B/16"):
        """
        Parameters
        ----------
        name : str
            Name of the dataset (e.g., "KITTI", "nuScenes").
        input_idx_to_name : dict[int, str]
            Mapping from raw input class indices to class names. (e.g., {0: "car", 1: "pedestrian", ...})
        field_dims : dict[str, int]
            Mapping of point field names to their dimensionalities (e.g., {"color": 3, "intensity": 1, ...}).
            'xyz' will always be added automatically if missing.
        scan_type: ScanType
            Type of scan (e.g., SINGLE, MULTI, SAMPLED).
        task_type: TaskType or List[TaskType]
            Type of task(s) supported by the dataset (e.g., CLASSIFICATION, SEGMENTATION).
        name_to_input_idx : dict[str, int], optional
            Optional explicit mapping from class name back to input index. Inferred automatically if None.
        semantic_ignore_overide : list[int], optional
            List of input class indices to ignore during semantic segmentation. If left as None, 
            only the background/"ignored" class is automatically filtered.
        detection_ignore_overide : list[int], optional
            List of input class indices to ignore during bounding box evaluation. If left as None, 
            only the background/"ignored" class is automatically filtered.
        clip_model_name : str, optional
            Name of the CLIP model to use for generating text embeddings of class names. Default is "ViT-B/16".
        """
        # Initialize core identifiers
        self.name = name

        self.labels = LabelMetadata(input_idx_to_name, name_to_input_idx, clip_model_name)

        self.scan_type = scan_type
        self.scan_type_idx = np.array([SCAN_TYPE_TO_IDX[scan_type]], dtype=np.int32)
        
        self.task_type = task_type
        task_type_list = [task_type] if not isinstance(task_type, list) else list(task_type)
        self.task_type_idx = np.array([TASK_TYPE_TO_IDX[tt] for tt in task_type_list], dtype=np.int32)

        # Compute optional ignore_filters
        if semantic_ignore_overide is not None:
            self.semantic_filter = self.IgnoredFilter(semantic_ignore_overide, self.labels)
        else:
            self.semantic_filter = None

        if detection_ignore_overide is not None:
            self.detection_filter = self.IgnoredFilter(detection_ignore_overide, self.labels)
        else:
            self.detection_filter = None

        # Setup fields
        self._init_fields(field_dims)

    def _init_fields(self, field_dims: Dict[str, int]):
        """Initializes and validates dataset field dimensions."""
        self.field_dims = dict(field_dims)
        self.field_dims.setdefault("xyz", 3)
        
        for k, dim in self.field_dims.items():
            if not isinstance(dim, int) or dim <= 0:
                raise ValueError(f"Invalid dimension for field '{k}' in dataset '{self.name}': {dim}")

    @property
    def fields(self) -> List[str]:
        """List of field names available in this dataset."""
        return list(self.field_dims.keys())

    def has_field(self, field: str) -> bool:
        """Return True if the dataset contains the specified field."""
        return field in self.field_dims

    def to_device(self, device: Union[str, torch.device]):
        """Recursively moves all encapsulated metadata tensors to the given device."""
        for key, value in self.__dict__.items():
            if hasattr(value, "to_device"):
                value.to_device(device)
            elif isinstance(value, torch.Tensor):
                setattr(self, key, value.to(device))
        return self

    def __repr__(self):
        return (
            f"DatasetMetadata(name={self.name}, "
            f"scan_type={self.scan_type}, "
            f"task_type={self.task_type}, "
            f"labels={self.labels}, "
            f"semantic_filter={self.semantic_filter}, "
            f"detection_filter={self.detection_filter}, "
            f"field_dims={self.field_dims})"
        )

    @property
    def box_label_embeddings(self):
        """
        Retrieves the valid label embeddings for bounding box detection.
        Filters out any embeddings associated with classes ignored by the detection filter.
        """
        if self.detection_filter is None:
            label_embs = self.labels.embeddings
        else:
            valid_mask = self.detection_filter.valid_mask[:-1]
            label_embs = self.labels.embeddings[valid_mask]
        return label_embs

    @property
    def box_label_names(self):
        """
        Retrieves the valid label names for bounding box detection.
        Filters out any names associated with classes ignored by the detection filter.
        """
        if self.detection_filter is None:
            label_names = self.labels.names
        else:
            mask = self.detection_filter.valid_mask[:-1].tolist()
            label_names = [n for m, n in zip(mask, self.labels.names) if m]
        return label_names
    
    @property
    def semantic_label_embeddings(self):
        """
        Retrieves the valid label embeddings for semantic segmentation.
        Filters out any embeddings associated with classes ignored by the semantic filter.
        """
        if self.semantic_filter is None:
            label_embs = self.labels.embeddings
        else:
            valid_mask = self.semantic_filter.valid_mask[:-1]
            label_embs = self.labels.embeddings[valid_mask]
        return label_embs

    @property
    def semantic_label_names(self):
        """
        Retrieves the valid label names for semantic segmentation.
        Filters out any names associated with classes ignored by the semantic filter.
        """
        if self.semantic_filter is None:
            label_names = self.labels.names
        else:
            mask = self.semantic_filter.valid_mask[:-1].tolist()
            label_names = [n for m, n in zip(mask, self.labels.names) if m]
        return label_names
    
    def input_to_semantic_idx(self, input_idx: torch.Tensor):
        """
        Maps input index space to the internal contiguous index space for semantic segmentation.
        If a semantic filter is present, it applies the associated forward mapping and ignore index.
        
        Args:
            input_idx (torch.Tensor): Tensor of labels in the raw input index space.
            
        Returns:
            Tuple[torch.Tensor, int]: The mapped tensor and its corresponding ignore index.
        """
        targets = self.labels.to_internal_idx(input_idx)
        if self.semantic_filter is None:
            ignore_index = self.labels.ignore_idx
        else:
            targets = self.semantic_filter.forward_map[targets]
            ignore_index = self.semantic_filter.ignore_idx
        return targets, ignore_index

    def input_to_box_idx(self, input_idx: torch.Tensor):
        """
        Maps input index space to the internal contiguous index space for bounding box detection.
        If a detection filter is present, it applies the associated forward mapping and ignore index.
        
        Args:
            input_idx (torch.Tensor): Tensor of labels in the raw input index space.
            
        Returns:
            Tuple[torch.Tensor, int]: The mapped tensor and its corresponding ignore index.
        """
        targets = self.labels.to_internal_idx(input_idx)
        if self.detection_filter is None:
            ignore_index = self.labels.ignore_idx
        else:
            targets = self.detection_filter.forward_map[targets]
            ignore_index = self.detection_filter.ignore_idx
        return targets, ignore_index

def preprocess_dict_sample(sample: dict, metadata: DatasetMetadata) -> dict:
    """
    Append metadata information to the sample.
    
    Parameters
    ----------
    sample : dict
        Sample dictionary containing fields like "xyz", "intensity", "label", "box", etc.
    metadata : DatasetMetadata
        Metadata describing the dataset.
    """
    sample["dataset_metadata"] = copy.deepcopy(metadata)
    return sample