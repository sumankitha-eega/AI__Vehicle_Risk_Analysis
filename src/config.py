"""Central configuration for the AI Autonomous Vehicle Risk Analysis system."""

from pathlib import Path
from typing import Dict, Tuple

# Project paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
INPUT_DIR: Path = PROJECT_ROOT / "input"
OUTPUT_DIR: Path = PROJECT_ROOT / "output"
MODELS_DIR: Path = PROJECT_ROOT / "models"

# Supported input video formats
SUPPORTED_EXTENSIONS: Tuple[str, ...] = (".mp4", ".avi", ".mov")

# COCO class ID mappings to autonomous driving categories
VEHICLE_CLASSES: Dict[int, str] = {
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

PEDESTRIAN_CLASSES: Dict[int, str] = {
    0: "Pedestrian",
}

OBSTACLE_CLASSES: Dict[int, str] = {
    10: "Hydrant",
    13: "Bench",
    15: "Animal",
    16: "Animal",
    17: "Animal",
    18: "Animal",
    19: "Animal",
    24: "Obstacle",
    25: "Obstacle",
    28: "Obstacle",
    56: "Obstacle",
    58: "Obstacle",
}

ALL_TARGET_CLASSES: Dict[int, str] = {
    **VEHICLE_CLASSES,
    **PEDESTRIAN_CLASSES,
    **OBSTACLE_CLASSES,
}

# Distinct BGR colors per object category/class
CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Car": (255, 195, 40),          # Bright Sky Blue
    "Motorcycle": (0, 150, 255),    # Vivid Orange
    "Bus": (200, 160, 255),         # Light pink
    "Truck": (190, 95, 255),        # Coral Pink
    "Bicycle": (210, 240, 40),      # Cyan-Teal
    "Pedestrian": (40, 40, 255),    # High-visibility Red
    "Obstacle": (0, 205, 255),      # Amber
    "Hydrant": (0, 205, 255),
    "Bench": (0, 205, 255),
    "Animal": (0, 120, 255),
    "Road Hazard": (30, 90, 255),   # Pothole / surface hazard
}

# Road Zone colors (STRICTLY per specification: LEFT=BLUE, CENTER=YELLOW, RIGHT=GREEN)
ZONE_NAMES: Tuple[str, str, str] = ("LEFT", "CENTER", "RIGHT")

ZONE_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "LEFT": (245, 120, 25),     # Blue
    "CENTER": (0, 220, 255),    # Yellow
    "RIGHT": (55, 210, 60),     # Green
}

# Zone overlay transparency
ZONE_FILL_ALPHA: float = 0.24
ZONE_BORDER_THICKNESS: int = 2

# Risk weights per object class (heuristic severity weights, not calibrated probabilities)
CLASS_RISK_WEIGHTS: Dict[str, float] = {
    "Pedestrian": 34.0,
    "Animal": 28.0,
    "Road Hazard": 22.0,
    "Obstacle": 22.0,
    "Hydrant": 18.0,
    "Bench": 18.0,
    "Truck": 26.0,
    "Bus": 26.0,
    "Car": 21.0,
    "Motorcycle": 19.0,
    "Bicycle": 20.0,
}

# Risk level thresholds (0-100 scale)
RISK_LOW_MAX: float = 35.0
RISK_MEDIUM_MAX: float = 65.0
NO_SAFE_PATH_THRESHOLD: float = 72.0
HIGH_RISK_DIFF_MARGIN: float = 5.0

# Detection & tracking defaults
DEFAULT_YOLO_MODEL: str = "yolo11s.pt"
DEFAULT_CONF_THRESHOLD: float = 0.28
DEFAULT_IOU_THRESHOLD: float = 0.45
DEFAULT_IMG_SIZE: int = 640

# Tracking parameters
TRACK_MAX_AGE: int = 12
TRACK_MIN_HITS: int = 1
TRACK_IOU_THRESHOLD: float = 0.22
TRACK_HISTORY_LEN: int = 20

# Scene cut detection threshold (normalized HSV histogram Bhattacharyya / L1 diff)
SCENE_CUT_HIST_THRESHOLD: float = 0.42

# Ego autonomous vehicle styling (violet, unused by any other class or zone)
EGO_COLOR_BGR: Tuple[int, int, int] = (210, 40, 150)
