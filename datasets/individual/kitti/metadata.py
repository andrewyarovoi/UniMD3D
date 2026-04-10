from UniMD3D.datasets.core.metadata import DatasetMetadata, ScanType, TaskType

# Create the metadata instance
KITTI_METADATA = DatasetMetadata(
    name="KITTI",
    input_idx_to_name = {
        0: 'car',
        1: 'pedestrian',
        2: 'cyclist',
        3: 'van',
        4: 'ignored', # truck
        5: 'ignored', # person_sitting
        6: 'ignored', # tram
        7: 'ignored'  # misc
    },
    field_dims={
        "intensity": 1
    },
    scan_type=ScanType.SINGLE,
    task_type=TaskType.DETECTION
)