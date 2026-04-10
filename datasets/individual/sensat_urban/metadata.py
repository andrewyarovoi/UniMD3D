from UniMD3D.datasets.core.metadata import DatasetMetadata, ScanType, TaskType

# Create the metadata instance
SENSAT_URBAN_METADATA = DatasetMetadata(
    name="SensatUrban",
    input_idx_to_name = {
        0: 'ground', 
        1: 'high vegetation', 
        2: 'buildings', 
        3: 'walls',
        4: 'bridge', 
        5: 'parking', 
        6: 'rail', 
        7: 'traffic roads', 
        8: 'street furniture',
        9: 'cars', 
        10: 'footpath', 
        11: 'bikes', 
        12: 'water'
    },
    field_dims={
        "color": 3
    },
    scan_type=ScanType.MULTI,
    task_type=TaskType.SEGMENTATION
)