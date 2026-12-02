"""
RoadBuddy AI - Phase 1 Inference Configuration & Sub-Step Hierarchy (1.1 -> 5.1)
================================================================================
Contains all absolute paths for input dataset videos, trained checkpoints,
the 13 self-descriptive sub-step output directories (`1.1_...` -> `5.1_...`),
and model hyperparameters optimized for NVIDIA RTX 3050 (FP16).
"""

from pathlib import Path
from typing import Dict, List, Tuple

# ==============================================================================
# 1. ABSOLUTE WORKSPACE & DATASET PATHS
# ==============================================================================
WORKSPACE_ROOT = Path(r"E:\AI Competition\Zalo_AIC_2025\RoadBuddy_AI")

INPUT_VIDEOS_DIR = Path(
    r"E:\AI Competition\Zalo_AIC_2025\RoadBuddy_AI\Dataset\traffic_buddy_train+public_test\train\videos"
)

OUTPUT_PHASE1_ROOT = Path(
    r"E:\AI Competition\Zalo_AIC_2025\RoadBuddy_AI\Dataset\Dataset_Inference\Phase_1"
)

# ==============================================================================
# 2. REORDERED & GROUPED PHASE 1 SUB-STEP DIRECTORIES (Step_1 -> Step_5)
# ==============================================================================
# Stage 1: Temporal Frame Sampling & Scene Windowing
STEP_1_ROOT = OUTPUT_PHASE1_ROOT / "Step_1"
STEP_1_1_DIR = STEP_1_ROOT / "1.1_frame_sampling"
STEP_1_2_DIR = STEP_1_ROOT / "1.2_scene_chunking"

# Stage 2: Multi-Task Perception (3 Branches split into 4 atomic sub-steps)
STEP_2_ROOT = OUTPUT_PHASE1_ROOT / "Step_2"
STEP_2_1_DIR = STEP_2_ROOT / "2.1_traffic_sign_detection"
STEP_2_2_DIR = STEP_2_ROOT / "2.2_traffic_light_detection"
STEP_2_3_DIR = STEP_2_ROOT / "2.3_lane_and_ego_offset"
STEP_2_4_DIR = STEP_2_ROOT / "2.4_road_surface_marking"

# Stage 3: Optimal Frame Scoring & High-Resolution Crop Extraction
STEP_3_ROOT = OUTPUT_PHASE1_ROOT / "Step_3"
STEP_3_1_DIR = STEP_3_ROOT / "3.1_optimal_frame_scoring"
STEP_3_2_DIR = STEP_3_ROOT / "3.2_optimal_crop_extraction"

# Stage 4: Deep Sign Identification & Two-Stage OCR + Regex
STEP_4_ROOT = OUTPUT_PHASE1_ROOT / "Step_4"
STEP_4_1_DIR = STEP_4_ROOT / "4.1_dinov2_sign_verification"
STEP_4_2_DIR = STEP_4_ROOT / "4.2_dbnet_text_detection"
STEP_4_3_DIR = STEP_4_ROOT / "4.3_vietocr_recognition"
STEP_4_4_DIR = STEP_4_ROOT / "4.4_regex_rule_parsing"

# Stage 5: Final Scene Aggregation & Specification JSON Export (directly under Step_5)
STEP_5_ROOT = OUTPUT_PHASE1_ROOT / "Step_5"
STEP_5_1_DIR = STEP_5_ROOT

PHASE1_SUBSTEPS_ORDER: List[Tuple[str, str, Path, str]] = [
    ("1.1", "Step_1/1.1_frame_sampling", STEP_1_1_DIR, "Temporal Frame Sampling (12.0 FPS)"),
    ("1.2", "Step_1/1.2_scene_chunking", STEP_1_2_DIR, "Scene Window Chunking (W = 4 Frames)"),
    ("2.1", "Step_2/2.1_traffic_sign_detection", STEP_2_1_DIR, "Branch 1A: Traffic Sign Detection & ByteTrack (YOLOv26l)"),
    ("2.2", "Step_2/2.2_traffic_light_detection", STEP_2_2_DIR, "Branch 1B: Traffic Light Detection & ByteTrack (YOLOv26)"),
    ("2.3", "Step_2/2.3_lane_and_ego_offset", STEP_2_3_DIR, "Branch 2: Lane Curves & Ego-Offset (CLRNet + Bidirectional Tracker)"),
    ("2.4", "Step_2/2.4_road_surface_marking", STEP_2_4_DIR, "Branch 3: Road Surface Marking Detection (YOLOv26)"),
    ("3.1", "Step_3/3.1_optimal_frame_scoring", STEP_3_1_DIR, "Optimal Frame Quality Scoring S(f) (Area + Sharpness)"),
    ("3.2", "Step_3/3.2_optimal_crop_extraction", STEP_3_2_DIR, "High-Resolution Top-K Optimal Crop Extraction"),
    ("4.1", "Step_4/4.1_dinov2_sign_verification", STEP_4_1_DIR, "DINOv2 Vector Matching & False-Positive Sign Discard"),
    ("4.2", "Step_4/4.2_dbnet_text_detection", STEP_4_2_DIR, "OCR Stage 1: Text Line Polygon Detection (DBNet)"),
    ("4.3", "Step_4/4.3_vietocr_recognition", STEP_4_3_DIR, "OCR Stage 2: Vietnamese Text Recognition (VietOCR)"),
    ("4.4", "Step_4/4.4_regex_rule_parsing", STEP_4_4_DIR, "OCR Stage 3: Legal Attribute Regex Parsing (Speed/Weight/Time)"),
    ("5.1", "Step_5", STEP_5_1_DIR, "Final Multi-Task Scene Aggregation & Specification JSON Export"),
]

SUBSTEP_ID_LIST: List[str] = [item[0] for item in PHASE1_SUBSTEPS_ORDER]

# ==============================================================================
# 3. ABSOLUTE MODEL CHECKPOINT PATHS (PHASE 1)
# ==============================================================================
CHECKPOINT_TRAFFIC_SIGN = Path(
    r"E:\AI Competition\Zalo_AIC_2025\RoadBuddy_AI\src\Phase_1\Train\Perception_Branch_1\train_traffic_sign\output\checkpoint\best.pt"
)
CHECKPOINT_TRAFFIC_LIGHT = Path(
    r"E:\AI Competition\Zalo_AIC_2025\RoadBuddy_AI\src\Phase_1\Train\Perception_Branch_1\train_traffic_sign_directionary\train_traffic_light\results\runs_traffic_light\yolo26_traffic_light\weights\best.pt"
)
CHECKPOINT_DINOV2_DB = Path(
    r"E:\AI Competition\Zalo_AIC_2025\RoadBuddy_AI\src\Phase_1\Train\Perception_Branch_1\train_traffic_sign_directionary\output\traffic_sign_embeddings_db.pt"
)
CHECKPOINT_LANE_CLRNET = Path(
    r"E:\AI Competition\Zalo_AIC_2025\RoadBuddy_AI\src\Phase_1\Train\Perception_Branch_2\result_train_lane_ego_offset\checkpoint\best.pt"
)
CHECKPOINT_ROAD_SURFACE = Path(
    r"E:\AI Competition\Zalo_AIC_2025\RoadBuddy_AI\src\Phase_1\Train\Perception_Branch_3\fine_tune_on_vietnam_dataset\outputs\checkpoint\best.pt"
)
CHECKPOINT_OCR_DBNET = Path(
    r"E:\AI Competition\Zalo_AIC_2025\RoadBuddy_AI\src\Phase_1\Train\OCR\text_detection\result_train_text_detection\dbnet_best.pth"
)
CHECKPOINT_OCR_VIETOCR = Path(
    r"E:\AI Competition\Zalo_AIC_2025\RoadBuddy_AI\src\Phase_1\Train\OCR\text_recognition\result_train_text_recognition\vietocr_best.pth"
)

# ==============================================================================
# 4. STAGE 1 HYPERPARAMETERS: SAMPLING & SCENE CHUNKING
# ==============================================================================
DEFAULT_SAMPLING_FPS: float = 12.0
SCENE_WINDOW_SIZE: int = 4

# ==============================================================================
# 5. STAGE 2 HYPERPARAMETERS: MULTI-TASK PERCEPTION & TRACKING
# ==============================================================================
# Sub-step 2.1: Traffic Sign (YOLOv26l + ByteTrack + HSV ROI Fallback)
YOLO_SIGN_CONF: float = 0.25
YOLO_SIGN_CONFIDENT_THRESH: float = 0.65
YOLO_SIGN_SINGLE_FRAME_CONF_THRESH: float = 0.78
ENABLE_HSV_SIGN_FALLBACK_PROPOSER: bool = True
CANDIDATE_SIGN_TRACK_ID_OFFSET: int = 5000

# Sub-step 2.2: Traffic Light (YOLOv26 + ByteTrack)
YOLO_LIGHT_CONF: float = 0.35
LIGHT_TRACK_ID_OFFSET: int = 10000

# Shared YOLO Inference Settings
YOLO_IOU_THRESH: float = 0.45
YOLO_IMGSZ: int = 1024
TRACKER_CONFIG: str = "bytetrack.yaml"

# Sub-step 2.3: Lane Detection & Optical Flow Tracker (CLRNet)
CLRNET_IMG_W: int = 800
CLRNET_IMG_H: int = 320
CLRNET_NUM_POINTS: int = 72
CLRNET_MAX_LANES: int = 4
CLRNET_EXIST_THRESH: float = 0.32
CLRNET_EMA_PROB_ALPHA: float = 0.55
CLRNET_EMA_COORD_ALPHA: float = 0.60
CLRNET_MIN_LOCK_FRAMES: int = 3
CLRNET_MAX_COAST_FRAMES: int = 48
CLRNET_MAX_TURN_YAW_NORM: float = 0.14
LANE_CENTER_TOLERANCE_PIXELS: float = 45.0

# Sub-step 2.4: Road Surface Marking (YOLOv26 - 19 VN fine-tuned classes + Bidirectional Tracker)
YOLO_SURFACE_CONF: float = 0.20
YOLO_SURFACE_LOW_CONF: float = 0.14
SURFACE_TRACK_MAX_GAP_FRAMES: int = 2
SURFACE_TRACK_MIN_HITS: int = 2
SURFACE_TRACK_SINGLE_HIGH_CONF: float = 0.38
ROAD_SURFACE_CODE_TO_ID: Dict[str, int] = {
    "BUS": 0, "DML": 1, "ETC": 2, "FB": 3, "JB": 4,
    "LA": 5, "LRA": 6, "LR": 6, "PC": 7, "RA": 8,
    "SA": 9, "SL": 10, "SLA": 11, "SLRA": 12, "SRA": 13,
    "UA": 14, "WDL": 15, "WSL": 16, "YDL": 17, "YSL": 18,
}
ROAD_SURFACE_CLASS_MAP: Dict[str, str] = {
    "LA": "arrow_left_only",
    "RA": "arrow_right_only",
    "SA": "arrow_straight_only",
    "SLA": "arrow_straight_or_left",
    "SRA": "arrow_straight_or_right",
    "LR": "arrow_left_or_right",
    "LRA": "arrow_left_or_right",
    "SLRA": "arrow_straight_left_or_right",
    "UA": "arrow_u_turn",
    "SL": "stop_line",
    "PC": "pedestrian_crossing",
    "DM": "diamond_warning_marking",
    "JB": "yellow_box_junction",
    "CL": "center_line",
    "BL": "border_edge_line",
    "FB": "fishbone_speed_reduction_marking",
    "WDL": "white_dashed_lane_line",
    "WSL": "white_solid_lane_line",
    "YDL": "yellow_dashed_center_line",
    "YSL": "yellow_solid_center_line",
    "SPL": "special_channelizing_line",
    "BUS": "bus_lane_marking",
    "DML": "vehicle_distance_marking",
    "ETC": "etc_toll_lane_marking",
}

# ==============================================================================
# 6. STAGE 3 HYPERPARAMETERS: OPTIMAL FRAME SCORING & CROP EXTRACTION
# ==============================================================================
OPTIMAL_SCORE_ALPHA: float = 0.6
TOP_K_CROPS_PER_TRACK: int = 2
CROP_PADDING_RATIO: float = 0.08

# ==============================================================================
# 7. STAGE 4 HYPERPARAMETERS: DINOV2 + DBNET + VIETOCR + REGEX
# ==============================================================================
DINOV2_IMG_SIZE: int = 224
DINOV2_FALLBACK_ACCEPT_THRESH: float = 0.45
DINOV2_SIMILARITY_OVERRIDE_THRESH: float = 0.58
YOLO_HIGH_CONF_KEEP_THRESH: float = 0.80

DBNET_BACKBONE: str = "resnet50"
DBNET_IMG_SIZE: int = 640
DBNET_BIN_THRESH: float = 0.3
DBNET_BOX_THRESH: float = 0.5
DBNET_UNCLIP_RATIO: float = 1.5


def ensure_output_directories(output_root: Path = OUTPUT_PHASE1_ROOT) -> None:
    """Creates all grouped Phase 1 Step_1..Step_5 sub-step directories if they do not exist."""
    if output_root.name.startswith("Step_"):
        output_root = output_root.parent
    output_root.mkdir(parents=True, exist_ok=True)
    for _, rel_path, _, _ in PHASE1_SUBSTEPS_ORDER:
        (output_root / rel_path).mkdir(parents=True, exist_ok=True)


def get_substep_json_path(substep_dir: Path, video_id: str) -> Path:
    """Returns standardized JSON path `<substep_dir>/<video_id>/<video_id>_<substep_name>.json`."""
    return substep_dir / video_id / f"{video_id}_{substep_dir.name}.json"
