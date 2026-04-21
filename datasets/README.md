# Datasets

This readme details how datasets are organized and how to add your own dataset for multi-dataset training.

## Folder Structure

This `datasets` subfolder contains 4 subfolders: 
- core: contains the definitions for `BasePointCloudDataset` and `DatasetMetadata` which are inherited by all other datasets
- augmentations: contains all of the code for applying augmentations to point clouds and their attributes
- individual: contains Dataset objects and metadatas for each individual dataset
- mixed: contains code for creating mixed datasets

## Adding New Dataset

Each dataset requires defining two files:
 - A `dataset.py` file which inherits from the `BasePointCloudDataset` and implements the dataset specific loading logic
 for getting samples.
 - A `metadata.py` file which specifies particular metadata for the dataset.

Please see below for more details for how to implement each of these files and what they do:

### TLDR
-   Ensure labels and class indices are non-negative (negative class indices will be auto ignored)
-   Keep spelling of fields consistent.
-   The class name `"ignored"` is reserved for ignored classes. Simply label a class index as ignored to ignore it
    during training and eval.
-   The class mapping from input class indices to dense learning indices is handled automatically. 

 ### dataset.py

 The `dataset.py` specifies the internal logic for getting a sample. Each dataset must extend `BasePointCloudDataset` 
 and implement at minimum the two core functions:
 - `def __len__(self):` Returns the number of samples in the dataset.
 - `def _load_sample(self, idx: int) -> dict:` Retrieves the sample as Dict[str, np.array]. Some things to keep in mind 
    when implementing `_load_sample`: 
    - The return dict must contain the key `xyz` (which should be a np.array of shape [N, 3])
    - The return dict can contain many other field, but you must keep the names consistent between all datasets. The 
    current fields names in use are `intensity`, `ambient`, `velocity`, `color`, and `normal`. Note the singular 
    spelling of each field and try to keep things consistent. The number of columns in a field must also remain 
    consistent across datasets (e.g., `data['color'].shape[1]` should always be 3).
    - The return dict can also contain up to two types of annotations:
        - `label` (required for classification and segmentation training): Contains a single label or (N, 1) array of 
        point-wise labels in their **original input index space**. Note that **negative labels** will be treated as the `"ignored"` class. Mapping to the internal contiguous index space is handled automatically elsewhere (e.g., `dataset_metadata.input_to_semantic_idx()`).
        - `box` (required for detection training): Contains ground truth bounding boxes for the point cloud. Should be 
        of shape (B, 11), where each row is a box and the first 4 elements are the box orientation as a quaternion 
        (box[0, :4] = [x, y, z, w]), the next 3 elements are the boxes centroid (box[0, 4:7] = [x, y, z]), the next 3 
        elements are the size (box[0, 7:10] = [size_x, size_y, size_z]), and the final column is the class index 
        in its **original input index space** (box[0, 10] = class_indx). The orientation should be in the point cloud frame, and all units should match the 
        point cloud. Thus, each row looks like: [rot_x, rot_y, rot_z, rot_w, x, y, z, size_x, size_y, size_z, 
        class_idx].
    - `BasePointCloudDataset.__getitem__` automatically runs `_load_sample`, applies augmentations, and inserts a `"dataset_metadata"` key containing the dataset's `DatasetMetadata` object.
    - An example return for `_load_sample` may look something like this:
        ```python
        return {
            "xyz": xyz,             # shape: (N, 3)
            "color": color,         # shape: (N, 3)
            "intensity": intensity, # shape: (N, 3)
            "label": label,         # shape: (N, 1) or (1, 1)
            "box": box              # shape: (B, 11)
        }
        ```

`datasets/individual/aevascenes/dataset.py` is a good simple example of a simple dataset.py implementation.

### metadata.py

The `metadata.py` should be an instance of `DatasetMetadata` and specifies some basic properties of the dataset, allowing
for context encoding and label mapping. The minimum required fields are:
-   `name`: A human readable name for the dataset.
-   `input_idx_to_name`: A dict(int, str) mapping class indices to class names. The class indices represent the labels 
returned in label and box. Note that multiple class indices can map to the same class name. The class name `"ignored"` 
is special and should be used for any class indices that should be ignored. The code will automatically handle 
`"ignored"` classes during preprocessing, so no further handling is needed. If a negative value is used as a class index
in the dataset and you do not want it ignored, you will need to manually reassign all labels of that class to a positive
class index in `_load_sample` and then add it to the `input_idx_to_name`.
-   `field_dims`: A dict(str, int) specifying the dimensions of each field. These keys (field names) must match the 
the outputs from `_load_sample` and the dimensions for a particular field must be consistent across all datasets. Note 
that the `xyz` field does not need to be specified as it is implied.
-   `scan_type`: A ScanType enum specifying if the dataset is 
    - `ScanType.SINGLE` (single-view): Each point cloud represents a single frame of a LiDAR or camera, with density 
    typically decreasing as you move away from the origin.
    - `ScanType.MULTI` (multi-view): Each point cloud is a reconstruction from multiple viewing angles, with density 
    typically fairly consistent, but still some occlusion
    - `ScanType.SAMPLED` (sampled): Each point cloud is sampled from a CAD or complete mesh files, with density 
    typically very consistent and occlusion very limited (e.g., Modelnet40). 
-   `task_type`: A TaskType enum or list(TaskType) specifying the available tasks for the datasets:
    - `TaskType.CLASSIFICATION`: For classification.
    - `TaskType.SEGMENTATION`: For semantic segmentation.
    - `TaskType.DETECTION`: For object detection with 7-DOF bounding boxes.
    - `TaskType.DETECTION_AXIS_ALIGNED`: For basic object detection with 6-DOF axis-aligned bounding boxes.
-   `semantic_ignore_overide`: (Optional) list of input indices to ignore during semantic segmentation specifically.
-   `detection_ignore_overide`: (Optional) list of input indices to ignore during detection specifically.

An example `metadata.py` is shown here for reference:
```python
from UniMD3D.datasets.core.metadata import DatasetMetadata, ScanType, TaskType

# Create the metadata instance
EXAMPLE_METADATA = DatasetMetadata(
    name="ExampleDataset",
    input_idx_to_name={
        0: "ignored",
        1: "car",
        2: "bus",
        3: "truck",
        4: "trailer",
        6: "car",
        10: "ignored"
    },
    field_dims={
        "intensity": 1,
        "velocity": 1,
    },
    scan_type=ScanType.SINGLE,
    task_type=[TaskType.SEGMENTATION, TaskType.DETECTION],
    detection_ignore_overide=[4] # e.g., ignore 'trailer' during detection training and evaluation
)
```

### Using Your New Dataset
To train a new dataset, you need to configure two files:

* **Dataset Config (`config/datasets/individual`):** Create a file to specify your augmentations. Use existing files like `config/datasets/individual/s3dis/default.py` as a template.
* **Experiment Config (`config/experiments`):** Add your new dataset and your desired batch size to the `train_datasets_and_batch_sizes` parameter in your chosen training configuration (e.g., `config/experiments/in_domain/indoor/framework+ptv3-layer_norm.py`).

You can now use `train.py` to train on your dataset. UniMD3D will automatically handle any varied attributes and differences in label spaces between datasets.
