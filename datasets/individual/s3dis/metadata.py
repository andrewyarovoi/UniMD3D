from UniMD3D.datasets.core.metadata import DatasetMetadata, ScanType, TaskType

# Create the metadata instance
S3DIS_METADATA = DatasetMetadata(
    name="S3DIS",
    input_idx_to_name = {
        0: "ceiling",
        1: "floor",
        2: "wall",
        3: "beam",
        4: "column",
        5: "window",
        6: "door",
        7: "table",
        8: "chair",
        9: "sofa",
        10: "bookcase",
        11: "board",
        12: "clutter"
    },
    field_dims={
        "color": 3,
        "normal": 3,
    },
    scan_type=ScanType.MULTI,
    task_type=[TaskType.SEGMENTATION, TaskType.DETECTION],
    detection_ignore_overide=[0, 1, 2, 3, 4, 5, 6, 12] # ceiling, floor, wall, beam, column, window, door, clutter
)