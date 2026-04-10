from UniMD3D.datasets.core.metadata import DatasetMetadata, ScanType, TaskType

# Create the metadata instance
MODELNET40_METADATA = DatasetMetadata(
    name="ModelNet40",
    input_idx_to_name={
        0: "airplane",
        1: "bathtub",
        2: "bed",
        3: "bench",
        4: "bookshelf",
        5: "bottle",
        6: "bowl",
        7: "car",
        8: "chair",
        9: "cone",
        10: "cup",
        11: "curtain",
        12: "desk",
        13: "door",
        14: "dresser",
        15: "flower_pot",
        16: "glass_box",
        17: "guitar",
        18: "keyboard",
        19: "lamp",
        20: "laptop",
        21: "mantel",
        22: "monitor",
        23: "night_stand",
        24: "person",
        25: "piano",
        26: "plant",
        27: "radio",
        28: "range_hood",
        29: "sink",
        30: "sofa",
        31: "stairs",
        32: "stool",
        33: "table",
        34: "tent",
        35: "toilet",
        36: "tv_stand",
        37: "vase",
        38: "wardrobe",
        39: "xbox"
    },
    field_dims={
        "normal": 3,
    },
    scan_type=ScanType.SAMPLED,
    task_type=TaskType.CLASSIFICATION
)

MODELNET10_METADATA = DatasetMetadata(
    name="ModelNet10",
    input_idx_to_name={
        0: "bathtub",
        1: "bed",
        2: "chair",
        3: "desk",
        4: "dresser",
        5: "monitor",
        6: "night_stand",
        7: "sofa",
        8: "table",
        9: "toilet"
    },
    field_dims={
        "normal": 3,
    },
    scan_type=ScanType.SAMPLED,
    task_type=TaskType.CLASSIFICATION
)