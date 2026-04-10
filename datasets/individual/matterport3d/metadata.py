from UniMD3D.datasets.core.metadata import DatasetMetadata, ScanType, TaskType

# Create the metadata instance
MATERPORT3D_METADATA = DatasetMetadata(
    name="Matterport3D",
    input_idx_to_name={
        0: "wall",
        1: "floor",
        2: "cabinet",
        3: "bed",
        4: "chair",
        5: "sofa",
        6: "table",
        7: "door",
        8: "window",
        9: "bookshelf",
        10: "picture",
        11: "counter",
        12: "desk",
        13: "curtain",
        14: "refrigerator",
        15: "shower curtain",
        16: "toilet",
        17: "sink",
        18: "bathtub",
        19: "other",
        20: "ceiling",
    },
    field_dims={
        "color": 3,
        "normal": 3,
    },
    scan_type=ScanType.MULTI,
    task_type=TaskType.SEGMENTATION
)