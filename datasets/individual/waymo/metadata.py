from UniMD3D.datasets.core.metadata import DatasetMetadata, ScanType, TaskType

# Create a metadata instance for segmentation task
WAYMO_METADATA = DatasetMetadata(
    name="Waymo",
    input_idx_to_name = {
        0: "car",
        1: "truck",
        2: "bus",
        3: "other vehicle",
        4: "motorcyclist",
        5: "bicyclist",
        6: "pedestrian",
        7: "sign",
        8: "traffic light",
        9: "pole",
        10: "construction cone",
        11: "bicycle",
        12: "motorcycle",
        13: "building",
        14: "vegetation",
        15: "tree trunk",
        16: "curb",
        17: "road",
        18: "lane marker",
        19: "other ground",
        20: "walkable",
        21: "sidewalk"
    },
    field_dims={
        "intensity": 1
    },
    scan_type=ScanType.SINGLE,
    task_type=TaskType.SEGMENTATION
)

# Create a metadata instance for detection task
WAYMO_DETECTION_METADATA = DatasetMetadata(
    name="Waymo",
    input_idx_to_name = {
        0: 'ignored', # UNKNOWN
        1: 'vehicle',
        2: 'pedestrian',
        3: 'ignored', # SIGN
        4: 'cyclist'
    },
    field_dims={
        "intensity": 1
    },
    scan_type=ScanType.SINGLE,
    task_type=TaskType.DETECTION
)