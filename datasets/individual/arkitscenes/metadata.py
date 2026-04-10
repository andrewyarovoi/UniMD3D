from UniMD3D.datasets.core.metadata import DatasetMetadata, ScanType, TaskType

# Create the metadata instance
ARKit_SCENES_METADATA = DatasetMetadata(
    name="ARKitScenes",
    input_idx_to_name={
        0: "bathtub",
        1: "bed",
        2: "cabinet",
        3: "chair",
        4: "dishwasher",
        5: "fireplace",
        6: "oven",
        7: "refrigerator",
        8: "shelf",
        9: "sink",
        10: "sofa",
        11: "stool",
        12: "stove",
        13: "table",
        14: "toilet",
        15: "tv_monitor",
        16: "washer"
    },
    field_dims={
        "color": 3,
        "normal": 3,
    },
    scan_type=ScanType.MULTI,
    task_type=TaskType.DETECTION
)