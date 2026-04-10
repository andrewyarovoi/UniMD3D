from UniMD3D.datasets.core.metadata import DatasetMetadata, ScanType, TaskType

# Create the metadata instance
SEM_KITTI_METADATA = DatasetMetadata(
    name="SemanticKITTI",
    input_idx_to_name={
        0: "ignored",
        1: "ignored",
        10: "car",
        11: "bicycle",
        13: "other-vehicle",
        15: "motorcycle",
        16: "other-vehicle",
        18: "truck",
        20: "other-vehicle",
        30: "person",
        31: "bicyclist",
        32: "motorcyclist",
        40: "road",
        44: "parking",
        48: "sidewalk",
        49: "other-ground",
        50: "building",
        51: "fence",
        52: "ignored",
        60: "road",
        70: "vegetation",
        71: "trunk",
        72: "terrain",
        80: "pole",
        81: "traffic-sign",
        99: "ignored",
        252: "car",
        253: "bicyclist",
        254: "person",
        255: "motorcyclist",
        256: "other-vehicle",
        257: "other-vehicle",
        258: "truck",
        259: "other-vehicle"
    },
    field_dims={
        "intensity": 1
    },
    scan_type=ScanType.SINGLE,
    task_type=TaskType.SEGMENTATION
)