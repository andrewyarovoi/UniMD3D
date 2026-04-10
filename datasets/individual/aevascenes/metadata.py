from UniMD3D.datasets.core.metadata import DatasetMetadata, ScanType, TaskType

# Create the metadata instance
AEVA_SCENES_METADATA = DatasetMetadata(
    name="AevaScenes",
    input_idx_to_name={
        0: "ignored",
        1: "car",
        2: "bus",
        3: "truck",
        4: "trailer",
        5: "vehicle_on_rails",
        6: "other_vehicle",
        7: "bicycle",
        8: "motorcycle",
        9: "pedestrian",
        10: "animal",
        11: "motorcyclist",
        12: "bicyclist",
        13: "traffic_item",
        14: "traffic_sign",
        15: "pole_trunk",
        16: "building",
        17: "other_structure",
        18: "vegetation",
        19: "road",
        20: "lane_boundary",
        21: "road_marking",
        22: "reflective_marker",
        23: "sidewalk",
        24: "other_ground"
    },
    field_dims={
        "intensity": 1,
        "velocity": 1,
    },
    scan_type=ScanType.SINGLE,
    task_type=[TaskType.SEGMENTATION, TaskType.DETECTION],
    detection_ignore_overide=[0, 16, 18, 19, 20, 21, 22, 23, 24] # ignored, building, vegetation, road, lane_boundary, road_marking, reflective_marker, sidewalk, other_ground
)