from UniMD3D.datasets.core.metadata import DatasetMetadata, ScanType, TaskType

# Create the metadata instance
SEMANTIC3D_METADATA = DatasetMetadata(
    name="Semantic3D",
    input_idx_to_name = {
        0: "ignored",
        1: "man-made terrain",
        2: "natural terrain",
        3: "high vegetation",
        4: "low vegetation",
        5: "buildings",
        6: "hard scape",
        7: "scanning artefacts",
        8: "cars"
    },
    field_dims={
        "color": 3,
        "intensity": 1,
    },
    scan_type=ScanType.SINGLE,
    task_type=TaskType.SEGMENTATION
)