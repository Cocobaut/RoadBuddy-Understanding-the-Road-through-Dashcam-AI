"""
Phase 4 Inference Configuration: Multimodal VLM (Qwen2.5-VL) Legal Reasoning & QA
=================================================================================
Links Phase 2 (Temporal Grounding & Top-K Keyframes) and Phase 3 (Hybrid Graph-RAG
Legal Provisions & Dense Vectors) with the fine-tuned Qwen2.5-VL-7B LoRA Adapter
(`src/Phase_4/Train/outputs/checkpoint/`) to produce final answers, per-option
confidence scores, temporal evidence, legal citations, reports, and dashboards in:
  `Dataset/Dataset_Inference/Phase_4/<video_id>/{input, output}`
"""

from pathlib import Path

# Project Root: E:\AI Competition\Zalo_AIC_2025\RoadBuddy_AI
# File path: <PROJECT_ROOT>/src/Phase_4/Inference/Local/config.py -> parents[4]
PROJECT_ROOT = Path(__file__).resolve().parents[4]

# Phase 4 Model & Checkpoint Paths (Local Machine)
BASE_MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"
PHASE4_CHECKPOINT_DIR = PROJECT_ROOT / "src" / "Phase_4" / "Train" / "outputs" / "checkpoint"
BEST_LORA_ADAPTER_DIR = PHASE4_CHECKPOINT_DIR / "qwen25_vl_best_lora_hf"
LAST_LORA_ADAPTER_DIR = PHASE4_CHECKPOINT_DIR / "qwen25_vl_last_lora_hf"
PHASE4_CHECKPOINT_TOML = PROJECT_ROOT / "config" / "Checkpoint" / "Phase_4" / "checkpoint.toml"
OFFLOAD_CACHE_DIR = Path(__file__).resolve().parent / "_offload_cache"

# Upstream Inference Directories (Phase 2 & Phase 3)
PHASE2_INFERENCE_ROOT = PROJECT_ROOT / "Dataset" / "Dataset_Inference" / "Phase_2"
PHASE3_INFERENCE_ROOT = PROJECT_ROOT / "Dataset" / "Dataset_Inference" / "Phase_3"

# Phase 4 Inference Output Root
PHASE4_INFERENCE_OUT_ROOT = PROJECT_ROOT / "Dataset" / "Dataset_Inference" / "Phase_4"

# Default Target Videos
DEFAULT_TARGET_VIDEOS = [
    "0ad45230_447_clip_006_0031_0037_N",
    "00af5b3a_305_clip_003_0012_0018_N",
    "00b9d4a3_129_clip_002_0009_0015_N",
]

# Dynamic Resolution Native Pixel Budgeting (aligned with Phase 4 QLoRA Training)
MIN_PIXELS = 196 * 28 * 28   # ~153K px
MAX_PIXELS = 384 * 28 * 28   # ~301K px (~728x420 16:9 dashcam keyframe)
CROP_MAX_PIXELS = 128 * 28 * 28  # ~100K px for zoomed-in high-res traffic sign crops

# Multi-Image & Context Limits
MAX_KEYFRAMES_PER_QUESTION = 2    # Top-2 Phase 2 keyframes (highest S'_t)
MAX_ACTIVE_CROPS_PER_QUESTION = 2 # Up to 2 high-res active sign crops (Phase 1/2)
TOP_K_RAG_FOR_PROMPT = 5          # Top-5 Phase 3 Hybrid Graph-RAG legal provisions

# Decoding & Dual-Pass Calibration Hyperparameters
MAX_NEW_TOKENS_COT = 2000         # Enough for full 4-section evidence + </đáp_án> without truncation
REPETITION_PENALTY = 1.05
TEMPERATURE_LOGIT_SOFTMAX = 1.0

# Dual-Scoring Ensemble Weights (Tuned for Fine-Tuned Epoch-3 Best Checkpoint: 80% Val Acc)
#   FinalScore(c) = W_VLM_COT   * P_vlm_cot(c)
#                 + W_VLM_LOGIT * P_vlm_logit(c)
#                 + W_RAG_ALIGN * P_rag_alignment(c)
W_VLM_COT = 0.70
W_VLM_LOGIT = 0.20
W_RAG_ALIGN = 0.10

# VRAM Auto-Tiering Thresholds (in GiB)
MIN_VRAM_FOR_PURE_GPU_4BIT_GB = 7.5


def resolve_default_adapter_dir() -> Path:
    """Prefers `qwen25_vl_best_lora_hf` if present, otherwise falls back to `qwen25_vl_last_lora_hf`."""
    if (BEST_LORA_ADAPTER_DIR / "adapter_model.safetensors").exists():
        return BEST_LORA_ADAPTER_DIR
    if (LAST_LORA_ADAPTER_DIR / "adapter_model.safetensors").exists():
        return LAST_LORA_ADAPTER_DIR
    return LAST_LORA_ADAPTER_DIR
