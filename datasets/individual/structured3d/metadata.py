from UniMD3D.datasets.core.metadata import DatasetMetadata, ScanType, TaskType

# Create the metadata instance
STRUCTURED3D_METADATA = DatasetMetadata(
    name="Structured3D",
    input_idx_to_name = {
        0: "wall",
        1: "floor",
        2: "cabinet",
        3: "bed",
        4: "chair",
        5: "sofa",
        6: "table",
        7: "door",
        8: "window",
        9: "picture",
        10: "desk",
        11: "shelves",
        12: "curtain",
        13: "dresser",
        14: "pillow",
        15: "mirror",
        16: "ceiling",
        17: "refrigerator",
        18: "television",
        19: "nightstand",
        20: "sink",
        21: "lamp",
        22: "other structure",
        23: "other furniture",
        24: "other prop",
    },
    field_dims={
        "color": 3,
        "normal": 3
    },
    scan_type=ScanType.SINGLE,
    task_type=TaskType.SEGMENTATION
)