"""
Phase 2 Inference Configuration: Keyframe Selection & Temporal Grounding
========================================================================
Loads fine-tuned SigLIP 2 checkpoints, Phase 1 inference outputs, and question
datasets to produce temporal grounding results and Top-K keyframes in
Dataset/Dataset_Inference/Phase_2/<video_id>/{input, outputs}.
"""

from pathlib import Path

# Project Root: E:\AI Competition\Zalo_AIC_2025\RoadBuddy_AI
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Checkpoint Paths (Phase 2 Trained SigLIP 2)
PHASE2_CHECKPOINT_DIR = PROJECT_ROOT / "src" / "Phase_2" / "Train" / "outputs" / "checkpoint"
SIGLIP2_HF_DIR = PHASE2_CHECKPOINT_DIR / "siglip2_best_hf"
SIGLIP2_BEST_PT = PHASE2_CHECKPOINT_DIR / "siglip2_best.pt"
SIGLIP2_LAST_PT = PHASE2_CHECKPOINT_DIR / "siglip2_last.pt"
PHASE2_CHECKPOINT_TOML = PROJECT_ROOT / "config" / "Checkpoint" / "Phase_2" / "checkpoint.toml"

# Phase 1 Inference Input Paths
PHASE1_ROOT = PROJECT_ROOT / "Dataset" / "Dataset_Inference" / "Phase_1"
PHASE1_STEP1_SAMPLING_DIR = PHASE1_ROOT / "Step_1" / "1.1_frame_sampling"
PHASE1_STEP2_SIGN_DET_DIR = PHASE1_ROOT / "Step_2" / "2.1_traffic_sign_detection"
PHASE1_STEP2_LIGHT_DET_DIR = PHASE1_ROOT / "Step_2" / "2.2_traffic_light_detection"
PHASE1_STEP2_LANE_DIR = PHASE1_ROOT / "Step_2" / "2.3_lane_and_ego_offset"
PHASE1_STEP2_MARKING_DIR = PHASE1_ROOT / "Step_2" / "2.4_road_surface_marking"
PHASE1_STEP3_CROPS_DIR = PHASE1_ROOT / "Step_3" / "3.2_optimal_crop_extraction"
PHASE1_STEP4_TRACKS_DIR = PHASE1_ROOT / "Step_4" / "4.4_regex_rule_parsing"
PHASE1_STEP5_SCENES_DIR = PHASE1_ROOT / "Step_5"

# Benchmark Question Datasets
DATASET_RAW_ROOT = PROJECT_ROOT / "Dataset" / "traffic_buddy_train+public_test"
TRAIN_JSON_PATH = DATASET_RAW_ROOT / "train" / "train.json"
PUBLIC_TEST_JSON_PATH = DATASET_RAW_ROOT / "public_test" / "public_test.json"

# Phase 2 Inference Output Directory
PHASE2_INFERENCE_OUT_ROOT = PROJECT_ROOT / "Dataset" / "Dataset_Inference" / "Phase_2"

# Default Target Videos
DEFAULT_TARGET_VIDEOS = [
    "0ad45230_447_clip_006_0031_0037_N",
    "00af5b3a_305_clip_003_0012_0018_N",
    "00b9d4a3_129_clip_002_0009_0015_N",
]

# Temporal Grounding Hyperparameters (per Specification Section 3 - Phase 2)
MAX_TEXT_LEN = 64
TOP_K_KEYFRAMES = 4          # Top-K frames (3 to 4 frames per question)
MIN_TEMPORAL_NMS_SEC = 0.35  # Minimum gap between selected Top-K keyframes
GAUSSIAN_SIGMA_SEC = 1.65    # Bandwidth sigma for Gaussian Temporal Prior Regularization
PRIOR_FLOOR = 0.45           # Base prior floor so non-event frames retain visual sensitivity
ROI_BLEND_ALPHA = 0.28       # Blend weight for active object crop similarity
