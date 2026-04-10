from UniMD3D.datasets.core.metadata import DatasetMetadata, ScanType, TaskType

# Create the metadata instance
RURAL_MINI_METADATA = DatasetMetadata(
    name="RuralMini",
    input_idx_to_name={
        2: "ground",
        4: "vegetation",
        6: "structure",
        7: "ignored",
        11: "road",
        64: "vehicle",
        65: "humans",
        66: "object"
    },
    field_dims={
        "intensity": 1,
        "ambient": 1
    },
    scan_type=ScanType.SINGLE,
    task_type=TaskType.SEGMENTATION
)