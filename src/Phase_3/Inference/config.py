"""
Phase 3 Inference Configuration: Hybrid Graph-RAG Legal Retrieval
=================================================================
Connects Phase 1 (Perceptual Scene & Sign Tracks) + Phase 2 (Temporal Grounding
& Top-K Keyframes) with the Phase 3 Hybrid Graph-RAG Knowledge Base
(`src/Phase_3/Train/outputs/`) to retrieve and export legal provisions,
vectors, context prompts, and visual dashboards into:
  `Dataset/Dataset_Inference/Phase_3/<video_id>/{inputs, outputs}`
"""

from pathlib import Path

# Project Root: E:\AI Competition\Zalo_AIC_2025\RoadBuddy_AI
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Phase 3 Trained Graph-RAG Artifacts
PHASE3_TRAIN_OUTPUTS_DIR = PROJECT_ROOT / "src" / "Phase_3" / "Train" / "outputs"
LEGAL_CORPUS_NODES_JSON = PHASE3_TRAIN_OUTPUTS_DIR / "legal_corpus_nodes.json"
BM25_SPARSE_INDEX_PKL = PHASE3_TRAIN_OUTPUTS_DIR / "bm25_sparse_index.pkl"
DENSE_EMBEDDINGS_DB_PT = PHASE3_TRAIN_OUTPUTS_DIR / "legal_dense_embeddings_db.pt"
LEGAL_KG_JSON = PHASE3_TRAIN_OUTPUTS_DIR / "legal_knowledge_graph.json"
LEGAL_KG_PKL = PHASE3_TRAIN_OUTPUTS_DIR / "legal_knowledge_graph.pkl"
PHASE3_CHECKPOINT_TOML = PROJECT_ROOT / "config" / "Checkpoint" / "Phase_3" / "checkpoint.toml"

# Upstream Inference Directories (Phase 1 & Phase 2)
PHASE1_INFERENCE_ROOT = PROJECT_ROOT / "Dataset" / "Dataset_Inference" / "Phase_1"
PHASE1_STEP4_TRACKS_DIR = PHASE1_INFERENCE_ROOT / "Step_4" / "4.4_regex_rule_parsing"
PHASE1_STEP5_SCENES_DIR = PHASE1_INFERENCE_ROOT / "Step_5"

PHASE2_INFERENCE_ROOT = PROJECT_ROOT / "Dataset" / "Dataset_Inference" / "Phase_2"

# Phase 3 Inference Output Directory
PHASE3_INFERENCE_OUT_ROOT = PROJECT_ROOT / "Dataset" / "Dataset_Inference" / "Phase_3"

# Default Target Videos
DEFAULT_TARGET_VIDEOS = [
    "0ad45230_447_clip_006_0031_0037_N",
    "00af5b3a_305_clip_003_0012_0018_N",
    "00b9d4a3_129_clip_002_0009_0015_N",
]

# Hybrid Graph-RAG Hyperparameters
TOP_K_RETRIEVED_CHUNKS = 8   # Top-K legal chunks retrieved per question
BM25_CANDIDATE_POOL = 60     # Top-N BM25 candidates entering RRF
DENSE_CANDIDATE_POOL = 60    # Top-N Dense Cosine candidates entering RRF
RRF_K = 60                   # Reciprocal Rank Fusion constant (k = 60)
VISUAL_PINNING_BOOST = 0.055 # Direct visual code pinning RRF bonus
