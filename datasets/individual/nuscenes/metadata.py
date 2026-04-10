from UniMD3D.datasets.core.metadata import DatasetMetadata, ScanType, TaskType

# Create the metadata instance
NUSCENES_METADATA = DatasetMetadata(
    name="nuScenes",
    input_idx_to_name = {
        0: "ignored",
        1: "ignored",
        2: "pedestrian",
        3: "pedestrian",
        4: "pedestrian",
        5: "ignored",
        6: "pedestrian",
        7: "ignored",
        8: "ignored",
        9: "barrier",
        10: "ignored",
        11: "ignored",
        12: "traffic_cone",
        13: "ignored",
        14: "bicycle",
        15: "bus",
        16: "bus",
        17: "car",
        18: "construction_vehicle",
        19: "ignored",
        20: "ignored",
        21: "motorcycle",
        22: "trailer",
        23: "truck",
        24: "driveable_surface",
        25: "other_flat",
        26: "sidewalk",
        27: "terrain",
        28: "manmade",
        29: "ignored",
        30: "vegetation",
        31: "ignored"
    },
    field_dims={
        "intensity": 1
    },
    scan_type=ScanType.SINGLE,
    task_type=[TaskType.SEGMENTATION, TaskType.DETECTION],
    detection_ignore_overide=[0, 1, 5, 7, 8, 10, 11, 13, 19, 20, 24, 25, 26, 27, 28, 29, 30, 31] # ignored, driveable_surface, other_flat, sidewalk, terrain, manmade, vegetation
)