"""
RoadBuddy AI - Phase 3 Inference Pipeline: Hybrid Graph-RAG Legal Retrieval
===========================================================================
Takes inputs from Phase 1 (`Dataset/Dataset_Inference/Phase_1`) and Phase 2
(`Dataset/Dataset_Inference/Phase_2`) and executes the 3-Stage Hybrid Graph-RAG
retrieval engine built in `src/Phase_3/Train/outputs/`:
  1. Stage 1 (Direct Visual Entity Pinning): Exact O(1) lookup for traffic sign codes
     (e.g., W.207, P.130, P.131a, P.102, R.302a) and road markings (e.g., pedestrian_crossing,
     white_dashed_lane_line, arrow_straight_or_right) active in the Phase 2 grounded keyframes.
  2. Stage 2 (Hybrid BM25Okapi Sparse + Multi-View Dense Vector RRF):
     Encodes the composite query (Question + Choices + Grounded Phase 1/2 Visual Entities + OCR)
     into a 768-D L2-normalized dense vector (`intfloat/multilingual-e5-base`) and fuses
     BM25 sparse ranks with Dense cosine ranks via Reciprocal Rank Fusion (RRF, k=60).
  3. Stage 3 (1-Hop Multi-Relational Legal Knowledge Graph Traversal):
     Expands top primary seed nodes along legal edges (`DEFINED_IN_QCVN41`,
     `GOVERNED_BY_TRAFFIC_LAW`, `PENALIZED_BY_DECREE`, `UPDATED_BY_ND168`,
     `COORDINATED_SIGN_MARKING`, `HIERARCHY_RULE`) so every question receives
     both the QCVN 41:2019 sign/marking definition AND the governing Traffic Law /
     Decree 100 & Decree 168 penalty provisions.

Output Directory Structure per Video (`Dataset/Dataset_Inference/Phase_3/<video_id>/`):
  ├── inputs/
  │   ├── <video_id>_phase1_scenes.json       (Phase 1 Step 5 scene perceptual JSON)
  │   ├── <video_id>_phase1_tracks.json       (Phase 1 Step 4 identified sign tracks)
  │   ├── <video_id>_phase2_grounding.json    (Phase 2 temporal grounding & Top-K keyframes JSON)
  │   ├── <video_id>_questions.json           (Questions & choices for this video)
  │   ├── grounded_keyframes/                 (Top-K keyframe images from Phase 2 per question)
  │   └── active_crops/                       (High-res sign/light crops from Phase 1/2)
  └── outputs/
      ├── <video_id>_phase3_rag_retrieval.json (Full RAG results: composite query, retrieved chunks,
      │                                         verbatim legal text, scores, vector preview & paths)
      ├── vectors/
      │   ├── <video_id>_rag_vectors.pt        (PyTorch tensor bundle: query_embedding [1,768],
      │   │                                     retrieved_fused_embeddings [K,768], cosine_matrix)
      │   └── <question_id>_vectors.json       (Explicit 768-D float vectors for query & Top-K chunks
      │                                         along with pairwise cosine similarities)
      ├── retrieved_contexts/
      │   └── <question_id>_legal_context.md   (Ready-to-inject Vietnamese Legal Context Prompt for Phase 4 VLM)
      └── visualizations/
          └── <question_id>_graph_rag_dashboard.png (3-panel visual dashboard: Hybrid RRF Score breakdown,
                                                     1-Hop Legal Knowledge Subgraph, and Dense Vector Heatmap)
"""

import argparse
import json
import math
import os
import pickle
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# Import Phase 3 inference config and Phase 3 indexing utilities
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg

sys.path.insert(0, str(cfg.PROJECT_ROOT / "src" / "Phase_3" / "Train"))
from build_graph_rag_index import (
    encode_texts_with_transformer,
    query_bm25_index,
    tokenize_vietnamese_legal,
)


# ==============================================================================
# 1. Windows Long-Path Safe I/O Utilities
# ==============================================================================
def safe_win_path(p: Path) -> str:
    """Supports Windows paths > 245 chars."""
    s = str(p.resolve())
    if os.name == "nt" and len(s) >= 245 and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def safe_copy_file(src: Path, dst: Path) -> None:
    """Copies a file cleanly even on deep Windows paths."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(safe_win_path(src), "rb") as f_in, open(safe_win_path(dst), "wb") as f_out:
        shutil.copyfileobj(f_in, f_out, length=1024 * 1024)


# ==============================================================================
# 2. Phase 3 Hybrid Graph-RAG Inference Engine
# ==============================================================================
class HybridGraphRAGInferenceEngine:
    """
    Loads the pre-built Phase 3 Hybrid Graph-RAG Knowledge Base from
    `src/Phase_3/Train/outputs/` and runs 3-stage legal retrieval + vector export.
    """

    def __init__(self, device: Optional[str] = None):
        self.device = torch.device(device if device else ("cuda:0" if torch.cuda.is_available() else "cpu"))

        print("=" * 85)
        print("[Phase 3 Inference] Loading Hybrid Graph-RAG Knowledge Base Artifacts")
        print(f"  -> Artifacts Dir : {cfg.PHASE3_TRAIN_OUTPUTS_DIR}")
        print(f"  -> Compute Device: {self.device}")
        print("=" * 85)

        # 1. Load Corpus Nodes (879 structured legal chunks)
        with open(cfg.LEGAL_CORPUS_NODES_JSON, "r", encoding="utf-8") as f:
            corpus_payload = json.load(f)
        self.nodes: List[Dict[str, Any]] = corpus_payload["nodes"]
        self.num_nodes = len(self.nodes)

        # 2. Load Multi-Field Vietnamese BM25Okapi Sparse Index
        with open(cfg.BM25_SPARSE_INDEX_PKL, "rb") as f:
            self.bm25_data: Dict[str, Any] = pickle.load(f)

        # 3. Load Dense Vector Database (`legal_dense_embeddings_db.pt`)
        self.dense_db: Dict[str, Any] = torch.load(
            str(cfg.DENSE_EMBEDDINGS_DB_PT), map_location="cpu", weights_only=False
        )
        self.embed_model_name: str = str(self.dense_db["model_name"])
        self.embed_dim: int = int(self.dense_db["embedding_dim"])
        self.query_prefix: str = str(self.dense_db.get("query_prefix", ""))

        # 4. Load Multi-Relational Legal Knowledge Graph
        with open(cfg.LEGAL_KG_JSON, "r", encoding="utf-8") as f:
            self.graph_data: Dict[str, Any] = json.load(f)

        # 5. Load Transformer Embedding Model on GPU (`token=False` avoids expired HF cache token)
        print(f"  -> Loading Dense Retriever Transformer: '{self.embed_model_name}' (dim={self.embed_dim})...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.embed_model_name, token=False)
        self.model = AutoModel.from_pretrained(self.embed_model_name, token=False).to(self.device).eval()

        print(
            f"  -> Ready: {self.num_nodes} Legal Chunks | "
            f"{self.bm25_data['vocab_size']} BM25 Terms | "
            f"{self.graph_data['num_edges']} Knowledge Graph Edges"
        )

    def extract_grounded_visual_signals(
        self,
        q_grounding: Dict[str, Any],
        phase1_tracks_data: Dict[str, Any],
        phase1_scenes_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Extracts visual sign codes, sign categories, road markings, ego-lane states,
        and OCR texts from Phase 2's grounded keyframes and matched Phase 1 tracks.
        """
        # Map track_id -> track dict from Phase 1 Step 4
        all_tracks = (
            phase1_tracks_data.get("identified_tracks")
            or phase1_tracks_data.get("tracks")
            or []
        )
        track_by_id: Dict[int, Dict[str, Any]] = {}
        for tr in all_tracks:
            tid = int(tr.get("track_id", -1))
            track_by_id[tid] = tr

        # Map scene_id -> scene dict from Phase 1 Step 5
        scene_by_id: Dict[int, Dict[str, Any]] = {}
        for sc in phase1_scenes_data.get("scenes", []):
            scene_by_id[int(sc.get("scene_id", -1))] = sc

        visual_sign_codes: List[str] = []
        visual_sign_categories: List[str] = []
        visual_markings: List[str] = []
        ocr_texts: List[str] = []
        ego_lane_statuses: List[str] = []

        # 1. From Phase 2 `matched_phase1_tracks`
        for m_tr in q_grounding.get("matched_phase1_tracks", []):
            tid = int(m_tr.get("track_id", -1))
            code = str(m_tr.get("final_sign_code") or "").strip()
            cat = str(m_tr.get("category") or "").strip()
            if code and code != "UNKNOWN" and code not in visual_sign_codes:
                visual_sign_codes.append(code)
            if cat and cat not in visual_sign_categories:
                visual_sign_categories.append(cat)

            # Check DinoV2 top match or OCR from Phase 1 track
            raw_tr = track_by_id.get(tid, {})
            ocr_val = str(raw_tr.get("ocr_text") or "").strip()
            if ocr_val and ocr_val not in ocr_texts:
                ocr_texts.append(ocr_val)

        # 2. From Phase 2 Top-K Grounded Keyframes (`top_k_keyframes`)
        for kf in q_grounding.get("top_k_keyframes", []):
            for tid in kf.get("active_track_ids", []):
                raw_tr = track_by_id.get(int(tid), {})
                attrs = raw_tr.get("attributes") or {}
                code = str(attrs.get("code") or attrs.get("yolo_code") or raw_tr.get("final_sign_code") or "").strip()
                cat = str(raw_tr.get("class") or raw_tr.get("category") or "").strip()
                if code and code != "UNKNOWN" and code not in visual_sign_codes:
                    visual_sign_codes.append(code)
                if cat and cat not in visual_sign_categories:
                    visual_sign_categories.append(cat)

            for rm in kf.get("road_markings", []):
                rm_str = str(rm).strip()
                if rm_str and rm_str not in visual_markings:
                    visual_markings.append(rm_str)

            sc = scene_by_id.get(int(kf.get("scene_id", -1)), {})
            ego_pos = sc.get("ego_position") or {}
            l_status = str(ego_pos.get("lane_status") or "").strip()
            if l_status and l_status not in ego_lane_statuses:
                ego_lane_statuses.append(l_status)

        # 3. Also include semantic target markings from Phase 2 intent if present in video
        intent = q_grounding.get("semantic_intent") or {}
        for tm in intent.get("target_marking_types", []):
            if tm not in visual_markings:
                visual_markings.append(tm)

        return {
            "visual_sign_codes": visual_sign_codes,
            "visual_sign_categories": visual_sign_categories,
            "visual_markings": visual_markings,
            "ocr_texts": ocr_texts,
            "ego_lane_statuses": ego_lane_statuses,
        }

    def retrieve_for_question(
        self,
        q_grounding: Dict[str, Any],
        visual_signals: Dict[str, Any],
        top_k: int = cfg.TOP_K_RETRIEVED_CHUNKS,
    ) -> Dict[str, Any]:
        """
        Executes the 3-Stage Hybrid Graph-RAG Retrieval for a single question and returns:
          - Complete retrieval metadata & verbatim legal contents for Top-K nodes
          - Query embedding vector (768-D float list & tensor)
          - Top-K chunk embedding vectors (title, passage, fused 768-D vectors)
          - Pairwise cosine similarity matrix between query & Top-K chunks
          - Active 1-Hop Legal Knowledge Graph edges connecting the retrieved chunks
        """
        q_id = str(q_grounding.get("question_id", ""))
        question_text = str(q_grounding.get("question", "")).strip()
        choices = [str(c).strip() for c in q_grounding.get("choices", [])]

        sign_codes = visual_signals["visual_sign_codes"]
        sign_cats = visual_signals["visual_sign_categories"]
        markings = visual_signals["visual_markings"]
        ocr_texts = visual_signals["ocr_texts"]

        # Map English Phase 1 classes to Vietnamese legal terms to enrich query semantics
        vn_visual_hints: List[str] = []
        cat_vn_map = {
            "warning_sign": "biển báo nguy hiểm cảnh báo hình tam giác vàng",
            "prohibitory_sign": "biển báo cấm hình tròn viền đỏ",
            "mandatory_sign": "biển báo hiệu lệnh hình tròn nền xanh",
            "guide_sign": "biển chỉ dẫn hình chữ nhật vuông nền xanh",
            "auxiliary_sign": "biển phụ thuyết minh bổ sung",
        }
        marking_vn_map = {
            "pedestrian_crossing": "vạch người đi bộ qua đường vạch 7.1 nhường đường cho người đi bộ",
            "white_dashed_lane_line": "vạch nét đứt màu trắng phân chia các làn xe cùng chiều được phép chuyển làn",
            "white_solid_lane_line": "vạch nét liền màu trắng không được lấn làn đè vạch",
            "arrow_straight_or_right": "mũi tên chỉ hướng trên mặt đường đi thẳng hoặc rẽ phải vạch 9.3",
            "arrow_right_only": "mũi tên chỉ hướng rẽ phải",
            "arrow_straight_only": "mũi tên chỉ hướng đi thẳng",
            "bus_lane_marking": "vạch xe buýt vạch zíc zắc màu vàng làn đường dành riêng cho xe buýt",
        }
        for c in sign_cats:
            if c in cat_vn_map:
                vn_visual_hints.append(cat_vn_map[c])
        for m in markings:
            if m in marking_vn_map:
                vn_visual_hints.append(marking_vn_map[m])

        # Construct Composite RAG Query
        query_segments = [f"Câu hỏi: {question_text}"]
        if choices:
            query_segments.append("Các lựa chọn: " + " | ".join(choices))
        if sign_codes:
            query_segments.append("Mã biển báo nhận diện trong video: " + ", ".join(sign_codes))
        if markings:
            query_segments.append("Vạch kẻ đường trong khung hình: " + ", ".join(markings))
        if vn_visual_hints:
            query_segments.append("Ngữ cảnh thị giác: " + "; ".join(vn_visual_hints))
        if ocr_texts:
            query_segments.append("Chữ OCR trên biển: " + ", ".join(ocr_texts))

        composite_query = " | ".join(query_segments)
        bm25_tokens = tokenize_vietnamese_legal(composite_query)

        # ----------------------------------------------------------------------
        # Stage 1: Direct Visual Entity Pinning (O(1) Code & Class Hash Lookup)
        # ----------------------------------------------------------------------
        pinned_node_ids: List[int] = []
        pinned_reasons: Dict[int, str] = {}
        code_map = self.bm25_data["code_to_node_ids"]
        class_map = self.bm25_data["class_to_node_ids"]

        for sc in sign_codes:
            sc_up = sc.upper().strip()
            for cand in (sc_up, sc_up.replace(".", "")):
                for nid in code_map.get(cand, []):
                    if nid not in pinned_node_ids:
                        pinned_node_ids.append(nid)
                        pinned_reasons[nid] = f"Direct_Visual_Sign_Pinning({sc})"

        for mk in markings:
            mk_low = mk.lower().strip()
            for nid in class_map.get(mk_low, []) + code_map.get(mk.upper().strip(), []):
                if nid not in pinned_node_ids:
                    pinned_node_ids.append(nid)
                    pinned_reasons[nid] = f"Direct_Visual_Marking_Pinning({mk})"

        # ----------------------------------------------------------------------
        # Stage 2A: BM25Okapi Sparse Retrieval
        # ----------------------------------------------------------------------
        bm25_hits = query_bm25_index(
            self.bm25_data, composite_query, top_k=cfg.BM25_CANDIDATE_POOL
        )
        bm25_rank_map = {nid: rank for rank, (nid, _) in enumerate(bm25_hits, start=1)}
        bm25_score_map = {nid: float(sc) for nid, sc in bm25_hits}

        # ----------------------------------------------------------------------
        # Stage 2B: Multi-View Dense Vector Cosine Similarity
        # ----------------------------------------------------------------------
        q_embed_tensor = encode_texts_with_transformer(
            [composite_query],
            self.tokenizer,
            self.model,
            self.device,
            batch_size=1,
            max_length=320,
            prefix=self.query_prefix,
        )  # [1, 768] L2-normalized CPU float32 tensor
        q_vec_1d = q_embed_tensor.squeeze(0)  # [768]

        fused_mat: torch.Tensor = self.dense_db["fused_embeddings"]     # [879, 768]
        title_mat: torch.Tensor = self.dense_db["title_embeddings"]     # [879, 768]
        passage_mat: torch.Tensor = self.dense_db["passage_embeddings"] # [879, 768]

        fused_cos_sims = torch.matmul(fused_mat, q_vec_1d).numpy()      # [879]
        title_cos_sims = torch.matmul(title_mat, q_vec_1d).numpy()      # [879]
        passage_cos_sims = torch.matmul(passage_mat, q_vec_1d).numpy()  # [879]

        dense_order = np.argsort(-fused_cos_sims)[: cfg.DENSE_CANDIDATE_POOL]
        dense_rank_map = {int(nid): rank for rank, nid in enumerate(dense_order, start=1)}

        # ----------------------------------------------------------------------
        # Stage 2C: Hybrid Reciprocal Rank Fusion (RRF)
        # ----------------------------------------------------------------------
        candidate_nids = (
            set(bm25_rank_map.keys())
            | set(dense_rank_map.keys())
            | set(pinned_node_ids)
        )
        rrf_scores: Dict[int, float] = {}
        for nid in candidate_nids:
            r_bm25 = bm25_rank_map.get(nid, 500)
            r_dense = dense_rank_map.get(nid, 500)
            base_rrf = (1.0 / (cfg.RRF_K + r_bm25)) + (1.0 / (cfg.RRF_K + r_dense))

            if nid in pinned_node_ids:
                # Give strong boost to exact sign codes (e.g. W.207a/b/c, P.130, P.131a, P.102, R.302a)
                # while keeping sub-variants ordered by their dense + BM25 relevance
                eid_str = str(self.nodes[nid].get("entity_id", ""))
                is_exact_sign = any(
                    eid_str.upper().startswith(sc.upper()) for sc in sign_codes
                )
                pin_boost = cfg.VISUAL_PINNING_BOOST if is_exact_sign else (cfg.VISUAL_PINNING_BOOST * 0.70)
                base_rrf += pin_boost

            rrf_scores[nid] = base_rrf

        sorted_seed_nids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        primary_seeds = sorted_seed_nids[: max(4, top_k - 3)]

        # ----------------------------------------------------------------------
        # Stage 3: 1-Hop Multi-Relational Legal Knowledge Graph Expansion
        # ----------------------------------------------------------------------
        adj = self.graph_data["adjacency"]
        expanded_scores: Dict[int, float] = dict(rrf_scores)
        graph_provenance: Dict[int, str] = {}
        active_subgraph_edges: List[Dict[str, Any]] = []

        for nid in sorted_seed_nids:
            if nid in pinned_node_ids:
                graph_provenance[nid] = f"{pinned_reasons[nid]} + Hybrid_RRF"
            else:
                graph_provenance[nid] = "Hybrid_RRF (BM25 + Dense_e5)"

        priority_relations = {
            "GOVERNED_BY_TRAFFIC_LAW",
            "PENALIZED_BY_DECREE",
            "DEFINED_IN_QCVN41",
            "UPDATED_BY_ND168",
            "COORDINATED_SIGN_MARKING",
            "HIERARCHY_RULE",
        }

        for seed_nid in primary_seeds[:4]:
            seed_node = self.nodes[seed_nid]
            seed_eid = seed_node["entity_id"]
            neighbors = adj.get(str(seed_nid), [])
            for edge in neighbors:
                target_nid = int(edge["target_node_id"])
                rel = str(edge["relation"])
                w = float(edge["weight"])
                if rel in priority_relations:
                    # Combine graph edge weight with target node's own dense cosine similarity to question
                    target_cos = float(fused_cos_sims[target_nid])
                    hop_bonus = 0.018 * w + 0.22 * rrf_scores.get(seed_nid, 0.0) + 0.012 * max(0.0, target_cos)
                    new_score = rrf_scores.get(target_nid, 0.0) + hop_bonus
                    if target_nid not in expanded_scores or new_score > expanded_scores[target_nid]:
                        expanded_scores[target_nid] = new_score
                    if target_nid not in primary_seeds:
                        graph_provenance[target_nid] = (
                            f"1-Hop_Graph[{seed_eid} --({rel})--> {self.nodes[target_nid]['entity_id']}]"
                        )
                    active_subgraph_edges.append({
                        "source_node_id": seed_nid,
                        "source_entity_id": seed_eid,
                        "target_node_id": target_nid,
                        "target_entity_id": self.nodes[target_nid]["entity_id"],
                        "relation": rel,
                        "weight": w,
                    })

        # Ensure diversity across sources: avoid filling all Top-K slots with 10 sub-variants of W.207
        # Keep at most 3 sub-variants of the same base_code so Source 2 & Source 3 statutory laws fit in Top-K
        final_ranked_nids: List[int] = []
        base_code_counts: Dict[str, int] = {}
        for cand_nid in sorted(expanded_scores.keys(), key=lambda x: expanded_scores[x], reverse=True):
            node = self.nodes[cand_nid]
            b_code = str(node.get("base_code") or node.get("phase1_code") or "").strip().upper()
            if b_code and node.get("source_id") == "Source_1_Traffic_Signs_QCVN41":
                if base_code_counts.get(b_code, 0) >= 3:
                    continue
                base_code_counts[b_code] = base_code_counts.get(b_code, 0) + 1
            final_ranked_nids.append(cand_nid)
            if len(final_ranked_nids) >= top_k:
                break

        # Filter active subgraph edges to those touching at least one final Top-K node
        final_nid_set = set(final_ranked_nids)
        filtered_edges = [
            e for e in active_subgraph_edges
            if e["source_node_id"] in final_nid_set and e["target_node_id"] in final_nid_set
        ]
        # Also include direct edges in the knowledge graph among any pair of final Top-K nodes
        seen_edge_keys: Set[Tuple[int, int, str]] = {
            (e["source_node_id"], e["target_node_id"], e["relation"]) for e in filtered_edges
        }
        for u_nid in final_ranked_nids:
            for edge in adj.get(str(u_nid), []):
                v_nid = int(edge["target_node_id"])
                rel = str(edge["relation"])
                if v_nid in final_nid_set and (u_nid, v_nid, rel) not in seen_edge_keys:
                    seen_edge_keys.add((u_nid, v_nid, rel))
                    filtered_edges.append({
                        "source_node_id": u_nid,
                        "source_entity_id": self.nodes[u_nid]["entity_id"],
                        "target_node_id": v_nid,
                        "target_entity_id": self.nodes[v_nid]["entity_id"],
                        "relation": rel,
                        "weight": float(edge["weight"]),
                    })

        # ----------------------------------------------------------------------
        # Assemble Retrieved Chunks & Extract Their Dense Vectors
        # ----------------------------------------------------------------------
        retrieved_chunks: List[Dict[str, Any]] = []
        topk_fused_tensors: List[torch.Tensor] = []
        topk_title_tensors: List[torch.Tensor] = []
        topk_passage_tensors: List[torch.Tensor] = []

        for rank, nid in enumerate(final_ranked_nids, start=1):
            node = self.nodes[nid]
            f_vec = fused_mat[nid]
            t_vec = title_mat[nid]
            p_vec = passage_mat[nid]

            topk_fused_tensors.append(f_vec)
            topk_title_tensors.append(t_vec)
            topk_passage_tensors.append(p_vec)

            r_bm25 = bm25_rank_map.get(nid)
            r_dense = dense_rank_map.get(nid)
            base_rrf_val = rrf_scores.get(nid, 0.0)
            final_score_val = expanded_scores.get(nid, 0.0)

            retrieved_chunks.append({
                "rank": rank,
                "node_id": nid,
                "entity_id": node.get("entity_id"),
                "source_id": node.get("source_id"),
                "category": node.get("category"),
                "name": node.get("name"),
                "base_code": node.get("base_code", ""),
                "phase1_code": node.get("phase1_code", ""),
                "phase1_class": node.get("phase1_class", ""),
                "retrieval_method": graph_provenance.get(nid, "Hybrid_RRF"),
                "scores": {
                    "final_rrf_graph_score": round(float(final_score_val), 6),
                    "base_rrf_score": round(float(base_rrf_val), 6),
                    "graph_hop_bonus": round(float(final_score_val - base_rrf_val), 6),
                    "bm25_rank": r_bm25,
                    "bm25_sparse_score": round(float(bm25_score_map.get(nid, 0.0)), 4),
                    "dense_rank": r_dense,
                    "dense_fused_cosine_sim": round(float(fused_cos_sims[nid]), 6),
                    "dense_title_cosine_sim": round(float(title_cos_sims[nid]), 6),
                    "dense_passage_cosine_sim": round(float(passage_cos_sims[nid]), 6),
                },
                "content": {
                    "description": node.get("description", ""),
                    "legal_scope": node.get("legal_scope", ""),
                    "keywords": node.get("keywords", []),
                    "related_articles": node.get("related_articles", []),
                    "title_view": node.get("title_view", ""),
                    "passage_view": node.get("passage_view", ""),
                    "image_path": node.get("image_path", ""),
                },
                "vector_summary": {
                    "embedding_model": self.embed_model_name,
                    "embedding_dim": self.embed_dim,
                    "l2_norm": round(float(torch.norm(f_vec, p=2).item()), 6),
                    "fused_vector_first_12_dims": [round(float(x), 6) for x in f_vec[:12].tolist()],
                },
            })

        topk_fused_stack = torch.stack(topk_fused_tensors, dim=0)     # [K, 768]
        topk_title_stack = torch.stack(topk_title_tensors, dim=0)     # [K, 768]
        topk_passage_stack = torch.stack(topk_passage_tensors, dim=0) # [K, 768]

        # Compute [K, K] pairwise chunk cosine similarity matrix
        chunk_pairwise_cos = torch.matmul(topk_fused_stack, topk_fused_stack.T).numpy()

        return {
            "question_id": q_id,
            "question": question_text,
            "choices": choices,
            "ground_truth_answer": q_grounding.get("ground_truth_answer"),
            "phase2_top_keyframes": [
                {
                    "rank": kf["rank"],
                    "frame_idx": kf["frame_idx"],
                    "timestamp_sec": kf["timestamp_sec"],
                    "regularized_score_S_prime_t": kf["regularized_score_S_prime_t"],
                    "keyframe_image_path": f"inputs/grounded_keyframes/{q_id}/{Path(kf['keyframe_image_path']).name}",
                }
                for kf in q_grounding.get("top_k_keyframes", [])
            ],
            "extracted_visual_signals": visual_signals,
            "composite_rag_query": composite_query,
            "bm25_query_tokens": bm25_tokens,
            "query_vector_summary": {
                "embedding_model": self.embed_model_name,
                "embedding_dim": self.embed_dim,
                "query_prefix": self.query_prefix,
                "l2_norm": round(float(torch.norm(q_vec_1d, p=2).item()), 6),
                "vector_first_16_dims": [round(float(x), 6) for x in q_vec_1d[:16].tolist()],
            },
            "pinned_visual_node_ids": pinned_node_ids,
            "num_retrieved_chunks": len(retrieved_chunks),
            "retrieved_legal_chunks": retrieved_chunks,
            "knowledge_graph_subgraph_edges": filtered_edges,
            "_tensors": {
                "query_embedding": q_vec_1d,                  # [768]
                "topk_fused_embeddings": topk_fused_stack,    # [K, 768]
                "topk_title_embeddings": topk_title_stack,    # [K, 768]
                "topk_passage_embeddings": topk_passage_stack,# [K, 768]
                "chunk_pairwise_cosine": chunk_pairwise_cos,  # [K, K]
            },
        }


# ==============================================================================
# 3. Context Markdown Generator & 3-Panel Graph-RAG Dashboard Visualizer
# ==============================================================================
def build_vlm_legal_context_markdown(video_id: str, q_rag: Dict[str, Any]) -> str:
    """
    Formats the retrieved Hybrid Graph-RAG legal chunks into a structured Vietnamese
    Legal Context Prompt ready for Phase 4 Multimodal VLM (Qwen2.5-VL) Reasoning.
    """
    q_id = q_rag["question_id"]
    vis = q_rag["extracted_visual_signals"]
    lines = [
        f"# [RoadBuddy Phase 3 - Hybrid Graph-RAG Legal Context] Video: `{video_id}` | Question: `{q_id}`",
        "",
        "## 1. Câu hỏi & Các lựa chọn",
        f"- **Câu hỏi**: {q_rag['question']}",
    ]
    if q_rag.get("choices"):
        lines.append("- **Các lựa chọn**:")
        for c in q_rag["choices"]:
            lines.append(f"  - {c}")

    lines.extend([
        "",
        "## 2. Tín hiệu thị giác từ Phase 1 & Phase 2 (Grounded Keyframes)",
        f"- **Mã biển báo phát hiện**: `{', '.join(vis['visual_sign_codes']) or 'Không có'}`",
        f"- **Nhóm biển báo**: `{', '.join(vis['visual_sign_categories']) or 'Không có'}`",
        f"- **Vạch kẻ mặt đường**: `{', '.join(vis['visual_markings']) or 'Không có'}`",
        f"- **Top-4 Keyframes (Phase 2)**: "
        + ", ".join(
            f"Rank {kf['rank']}: Frame #{kf['frame_idx']} ({kf['timestamp_sec']:.2f}s, S'_t={kf['regularized_score_S_prime_t']:.3f})"
            for kf in q_rag.get("phase2_top_keyframes", [])
        ),
        "",
        "## 3. Các điều khoản Pháp luật & Quy chuẩn QCVN 41:2019 truy xuất từ Hybrid Graph-RAG",
        "",
    ])

    for chunk in q_rag["retrieved_legal_chunks"]:
        sc = chunk["scores"]
        cnt = chunk["content"]
        lines.extend([
            f"### [Rank #{chunk['rank']}] `{chunk['entity_id']}` — {chunk['name']}",
            f"- **Nguồn dữ liệu**: `{chunk['source_id']}` | **Danh mục**: {chunk['category']}",
            f"- **Phương thức truy xuất**: `{chunk['retrieval_method']}`",
            f"- **Điểm số**: Final Graph-RRF = `{sc['final_rrf_graph_score']:.5f}` "
            f"(Dense Cosine = `{sc['dense_fused_cosine_sim']:.4f}` [Rank #{sc['dense_rank']}], "
            f"BM25 = `{sc['bm25_sparse_score']:.2f}` [Rank #{sc['bm25_rank']}])",
            f"- **Mô tả nhận diện**: {cnt['description']}",
            f"- **Nội dung quy định & Phạm vi hiệu lực**: {cnt['legal_scope']}",
            f"- **Căn cứ pháp lý liên quan**: {' | '.join(cnt.get('related_articles', []))}",
            "",
        ])

    return "\n".join(lines)


def render_graph_rag_dashboard(
    video_id: str,
    q_rag: Dict[str, Any],
    save_path: Path,
) -> None:
    """
    Renders a comprehensive 3-panel visual dashboard for Phase 3 Hybrid Graph-RAG:
      - Panel A (Top-Left): Horizontal bar chart of Top-8 Retrieved Legal Chunks showing
        Base RRF Score + 1-Hop Graph Expansion Bonus, annotated with Dense Cosine & BM25 scores.
      - Panel B (Top-Right): 1-Hop Multi-Relational Legal Knowledge Subgraph connecting
        Source 1 (Traffic Signs), Source 2 (Road Markings), and Source 3 (Statutory Laws & Penalties).
      - Panel C (Bottom): 768-D Dense Vector Activation Fingerprint (first 64 dimensions of
        Query Embedding vs Top-8 Retrieved Legal Chunk Embeddings + Cosine Similarity Matrix).
    """
    chunks = q_rag["retrieved_legal_chunks"]
    tensors = q_rag["_tensors"]
    q_vec = tensors["query_embedding"].numpy()             # [768]
    topk_mat = tensors["topk_fused_embeddings"].numpy()    # [K, 768]
    pairwise_cos = tensors["chunk_pairwise_cosine"]        # [K, K]

    fig = plt.figure(figsize=(18, 10.5), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.95], width_ratios=[1.15, 1.0], hspace=0.34, wspace=0.22)

    # --------------------------------------------------------------------------
    # Panel A: Hybrid RRF + 1-Hop Graph Score Breakdown
    # --------------------------------------------------------------------------
    ax_bar = fig.add_subplot(gs[0, 0])
    labels = [
        f"#{c['rank']} {c['entity_id'][:26]}\n({c['source_id'].split('_')[1]})"
        for c in reversed(chunks)
    ]
    base_rrf_vals = [c["scores"]["base_rrf_score"] for c in reversed(chunks)]
    hop_bonus_vals = [max(0.0, c["scores"]["graph_hop_bonus"]) for c in reversed(chunks)]
    y_pos = np.arange(len(chunks))

    ax_bar.barh(y_pos, base_rrf_vals, color="#2563eb", alpha=0.88, label="Stage 1+2: Visual Pinning + Hybrid RRF (BM25 + Dense e5)")
    ax_bar.barh(y_pos, hop_bonus_vals, left=base_rrf_vals, color="#10b981", alpha=0.90, label="Stage 3: 1-Hop Legal Knowledge Graph Bonus")

    for idx_c, c in enumerate(reversed(chunks)):
        sc = c["scores"]
        tot = sc["final_rrf_graph_score"]
        ax_bar.text(
            tot + 0.0012,
            idx_c,
            f"RRF={tot:.4f} | Cos={sc['dense_fused_cosine_sim']:.3f} | BM25={sc['bm25_sparse_score']:.1f}",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#111827",
        )

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, fontsize=8.5, fontweight="bold")
    ax_bar.set_xlabel("Hybrid Graph-RAG Retrieval Score", fontsize=9.5)
    ax_bar.set_title(
        f"A. Top-{len(chunks)} Retrieved Legal Chunks (BM25 + Dense Vector + Graph Expansion)",
        fontsize=10.5, fontweight="bold"
    )
    max_x = max((c["scores"]["final_rrf_graph_score"] for c in chunks), default=0.1)
    ax_bar.set_xlim(0, max_x * 1.48)
    ax_bar.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax_bar.legend(loc="lower right", fontsize=8.2)

    # --------------------------------------------------------------------------
    # Panel B: 1-Hop Multi-Relational Legal Knowledge Subgraph
    # --------------------------------------------------------------------------
    ax_graph = fig.add_subplot(gs[0, 1])
    sub_G = nx.DiGraph()

    source_color_map = {
        "Source_1_Traffic_Signs_QCVN41": "#f59e0b",          # Amber for Traffic Signs
        "Source_2_Road_Markings_And_Signals": "#3b82f6",     # Blue for Road Markings
        "Source_3_Legal_Documents_And_Penalties": "#10b981", # Emerald for Legal Clauses/Penalties
    }

    for c in chunks:
        eid = c["entity_id"]
        short_id = eid if len(eid) <= 22 else (eid[:19] + "...")
        sub_G.add_node(
            eid,
            label=f"#{c['rank']} {short_id}",
            color=source_color_map.get(c["source_id"], "#8b5cf6"),
            rank=c["rank"],
        )

    for edge in q_rag.get("knowledge_graph_subgraph_edges", [])[:18]:
        u = edge["source_entity_id"]
        v = edge["target_entity_id"]
        if u in sub_G.nodes and v in sub_G.nodes and u != v:
            sub_G.add_edge(u, v, relation=edge["relation"])

    if len(sub_G.nodes) > 0:
        pos = nx.spring_layout(sub_G, k=1.35, seed=42)
        node_colors = [sub_G.nodes[n].get("color", "#8b5cf6") for n in sub_G.nodes]
        nx.draw_networkx_nodes(
            sub_G, pos, ax=ax_graph, node_color=node_colors,
            node_size=1150, edgecolors="#1f2937", linewidths=1.5, alpha=0.92
        )
        nx.draw_networkx_edges(
            sub_G, pos, ax=ax_graph, edge_color="#6b7280",
            arrows=True, arrowsize=14, width=1.4, alpha=0.75,
            connectionstyle="arc3,rad=0.12"
        )
        node_labels = {n: sub_G.nodes[n]["label"] for n in sub_G.nodes}
        nx.draw_networkx_labels(sub_G, pos, labels=node_labels, ax=ax_graph, font_size=7.8, font_weight="bold")

        edge_labels = {
            (u, v): d["relation"].replace("GOVERNED_BY_", "").replace("DEFINED_IN_", "").replace("PENALIZED_BY_", "")[:16]
            for u, v, d in sub_G.edges(data=True)
        }
        if edge_labels:
            nx.draw_networkx_edge_labels(
                sub_G, pos, edge_labels=edge_labels, ax=ax_graph, font_size=6.8, font_color="#374151"
            )

    ax_graph.set_title(
        "B. Multi-Relational Legal Knowledge Subgraph (Amber=Sign, Blue=Marking, Green=Law/Decree)",
        fontsize=10.0, fontweight="bold"
    )
    ax_graph.axis("off")

    # --------------------------------------------------------------------------
    # Panel C (Bottom-Left): 768-D Dense Vector Activation Fingerprint (First 64 dims)
    # --------------------------------------------------------------------------
    ax_vec = fig.add_subplot(gs[1, 0])
    dim_slice = 64
    mat_slice = np.vstack([q_vec[:dim_slice], topk_mat[:, :dim_slice]])  # [K+1, 64]
    row_labels = ["Query Vector (e_Q)"] + [f"#{c['rank']} {c['entity_id'][:18]}" for c in chunks]

    im_vec = ax_vec.imshow(mat_slice, aspect="auto", cmap="RdBu_r", vmin=-0.12, vmax=0.12)
    ax_vec.set_yticks(np.arange(len(row_labels)))
    ax_vec.set_yticklabels(row_labels, fontsize=8.2, fontweight="bold")
    ax_vec.set_xlabel(f"Embedding Dimensions (First {dim_slice} of {q_vec.shape[0]}-D L2-Normalized Vector)", fontsize=9.0)
    ax_vec.set_title(
        f"C. Dense Vector Fingerprint ({q_rag['query_vector_summary']['embedding_model']}, 768-D)",
        fontsize=10.2, fontweight="bold"
    )
    fig.colorbar(im_vec, ax=ax_vec, fraction=0.025, pad=0.02)

    # --------------------------------------------------------------------------
    # Panel D (Bottom-Right): Pairwise Cosine Similarity Matrix among Retrieved Chunks
    # --------------------------------------------------------------------------
    ax_cos = fig.add_subplot(gs[1, 1])
    im_cos = ax_cos.imshow(pairwise_cos, cmap="YlGnBu", vmin=0.65, vmax=1.0)
    short_ticks = [f"#{c['rank']} {c['entity_id'][:12]}" for c in chunks]
    ax_cos.set_xticks(np.arange(len(chunks)))
    ax_cos.set_xticklabels(short_ticks, rotation=30, ha="right", fontsize=8.0)
    ax_cos.set_yticks(np.arange(len(chunks)))
    ax_cos.set_yticklabels(short_ticks, fontsize=8.0)

    for i in range(len(chunks)):
        for j in range(len(chunks)):
            val = pairwise_cos[i, j]
            ax_cos.text(
                j, i, f"{val:.2f}", ha="center", va="center",
                fontsize=7.5, color="white" if val > 0.85 else "#111827"
            )

    ax_cos.set_title("D. Semantic Coherence Matrix (Pairwise Cosine Similarity of Top-K Vectors)", fontsize=10.0, fontweight="bold")
    fig.colorbar(im_cos, ax=ax_cos, fraction=0.035, pad=0.03)

    vis = q_rag["extracted_visual_signals"]
    fig.suptitle(
        f"[Phase 3 Hybrid Graph-RAG] Video: {video_id} | {q_rag['question_id']}: {q_rag['question']}\n"
        f"Grounded Phase 1+2 Signals -> Signs: {vis['visual_sign_codes']} | Markings: {vis['visual_markings']}",
        fontsize=11.5, fontweight="bold", y=0.98
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(safe_win_path(save_path), bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# 4. Per-Video Phase 3 Inference Execution
# ==============================================================================
def process_single_video(
    video_id: str,
    engine: HybridGraphRAGInferenceEngine,
    out_root: Path,
) -> Dict[str, Any]:
    """
    Executes Phase 3 Hybrid Graph-RAG Inference for `video_id`, organizing:
      Dataset/Dataset_Inference/Phase_3/<video_id>/
        ├── inputs/
        └── outputs/
    """
    t0 = time.time()
    print("\n" + "-" * 85)
    print(f"[Phase 3 Inference] Processing Video: {video_id}")
    print("-" * 85)

    # 1. Locate Phase 1 & Phase 2 Upstream Files
    p2_video_dir = cfg.PHASE2_INFERENCE_ROOT / video_id
    p2_grounding_json = p2_video_dir / "outputs" / f"{video_id}_phase2_grounding.json"
    p2_questions_json = p2_video_dir / "input" / f"{video_id}_questions.json"
    p1_scenes_json = cfg.PHASE1_STEP5_SCENES_DIR / video_id / f"{video_id}.json"
    p1_tracks_json = cfg.PHASE1_STEP4_TRACKS_DIR / video_id / f"{video_id}_4.4_regex_rule_parsing.json"

    if not p2_grounding_json.exists():
        raise FileNotFoundError(
            f"Phase 2 output not found for {video_id}: {p2_grounding_json}. Run Phase 2 inference first."
        )

    with open(safe_win_path(p2_grounding_json), "r", encoding="utf-8") as f:
        phase2_data = json.load(f)
    with open(safe_win_path(p1_scenes_json), "r", encoding="utf-8") as f:
        phase1_scenes = json.load(f)
    with open(safe_win_path(p1_tracks_json), "r", encoding="utf-8") as f:
        phase1_tracks = json.load(f)

    # 2. Create `Dataset/Dataset_Inference/Phase_3/<video_id>/{inputs, outputs}`
    video_out_dir = out_root / video_id
    inputs_dir = video_out_dir / "inputs"
    inputs_kf_dir = inputs_dir / "grounded_keyframes"
    inputs_crops_dir = inputs_dir / "active_crops"

    outputs_dir = video_out_dir / "outputs"
    vectors_dir = outputs_dir / "vectors"
    contexts_dir = outputs_dir / "retrieved_contexts"
    viz_dir = outputs_dir / "visualizations"

    for d in [inputs_dir, inputs_kf_dir, inputs_crops_dir, outputs_dir, vectors_dir, contexts_dir, viz_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 3. Populate `inputs/` from Phase 1 and Phase 2
    safe_copy_file(p1_scenes_json, inputs_dir / f"{video_id}_phase1_scenes.json")
    safe_copy_file(p1_tracks_json, inputs_dir / f"{video_id}_phase1_tracks.json")
    safe_copy_file(p2_grounding_json, inputs_dir / f"{video_id}_phase2_grounding.json")
    if p2_questions_json.exists():
        safe_copy_file(p2_questions_json, inputs_dir / f"{video_id}_questions.json")

    # Copy active object crops from Phase 2 `outputs/crops/` into `inputs/active_crops/`
    p2_crops_dir = p2_video_dir / "outputs" / "crops"
    if p2_crops_dir.exists():
        for cf in p2_crops_dir.glob("*.jpg"):
            safe_copy_file(cf, inputs_crops_dir / cf.name)

    # Copy grounded Top-K keyframes from Phase 2 `outputs/keyframes/<qid>/` into `inputs/grounded_keyframes/<qid>/`
    p2_kf_dir = p2_video_dir / "outputs" / "keyframes"
    if p2_kf_dir.exists():
        for q_sub in p2_kf_dir.iterdir():
            if q_sub.is_dir():
                for kf_img in q_sub.glob("*.jpg"):
                    safe_copy_file(kf_img, inputs_kf_dir / q_sub.name / kf_img.name)

    # 4. Run Hybrid Graph-RAG Retrieval for each question of `video_id`
    questions_rag_results: List[Dict[str, Any]] = []
    pt_vector_bundle: Dict[str, Any] = {
        "video_id": video_id,
        "embedding_model": engine.embed_model_name,
        "embedding_dim": engine.embed_dim,
        "questions": {},
    }

    for q_grounding in phase2_data.get("questions_grounding", []):
        q_id = str(q_grounding.get("question_id", ""))
        visual_signals = engine.extract_grounded_visual_signals(
            q_grounding=q_grounding,
            phase1_tracks_data=phase1_tracks,
            phase1_scenes_data=phase1_scenes,
        )

        q_rag = engine.retrieve_for_question(
            q_grounding=q_grounding,
            visual_signals=visual_signals,
            top_k=cfg.TOP_K_RETRIEVED_CHUNKS,
        )

        # Extract raw tensors before serializing JSON
        tensors = q_rag.pop("_tensors")
        q_vec_tensor: torch.Tensor = tensors["query_embedding"]
        topk_fused_tensor: torch.Tensor = tensors["topk_fused_embeddings"]
        topk_title_tensor: torch.Tensor = tensors["topk_title_embeddings"]
        topk_passage_tensor: torch.Tensor = tensors["topk_passage_embeddings"]
        pairwise_cos_np: np.ndarray = tensors["chunk_pairwise_cosine"]

        # 4A. Save full 768-D float vectors to `outputs/vectors/<question_id>_vectors.json`
        q_vec_json_path = vectors_dir / f"{q_id}_vectors.json"
        q_vec_payload = {
            "video_id": video_id,
            "question_id": q_id,
            "question": q_rag["question"],
            "composite_rag_query": q_rag["composite_rag_query"],
            "embedding_model": engine.embed_model_name,
            "embedding_dim": engine.embed_dim,
            "query_vector_768d": [round(float(x), 6) for x in q_vec_tensor.tolist()],
            "retrieved_chunk_vectors_768d": [
                {
                    "rank": c["rank"],
                    "node_id": c["node_id"],
                    "entity_id": c["entity_id"],
                    "source_id": c["source_id"],
                    "name": c["name"],
                    "query_cosine_similarity": c["scores"]["dense_fused_cosine_sim"],
                    "final_rrf_graph_score": c["scores"]["final_rrf_graph_score"],
                    "fused_vector_768d": [round(float(x), 6) for x in topk_fused_tensor[idx_c].tolist()],
                    "title_vector_768d": [round(float(x), 6) for x in topk_title_tensor[idx_c].tolist()],
                    "passage_vector_768d": [round(float(x), 6) for x in topk_passage_tensor[idx_c].tolist()],
                }
                for idx_c, c in enumerate(q_rag["retrieved_legal_chunks"])
            ],
            "pairwise_chunk_cosine_matrix": [
                [round(float(val), 6) for val in row]
                for row in pairwise_cos_np.tolist()
            ],
        }
        with open(safe_win_path(q_vec_json_path), "w", encoding="utf-8") as f:
            json.dump(q_vec_payload, f, ensure_ascii=False, indent=2)

        # Store in PyTorch bundle
        pt_vector_bundle["questions"][q_id] = {
            "query_embedding": q_vec_tensor,
            "topk_node_ids": [c["node_id"] for c in q_rag["retrieved_legal_chunks"]],
            "topk_entity_ids": [c["entity_id"] for c in q_rag["retrieved_legal_chunks"]],
            "topk_fused_embeddings": topk_fused_tensor,
            "topk_title_embeddings": topk_title_tensor,
            "topk_passage_embeddings": topk_passage_tensor,
            "pairwise_cosine_matrix": torch.from_numpy(pairwise_cos_np),
        }

        # 4B. Save Formatted Vietnamese Legal Context Markdown (`outputs/retrieved_contexts/<question_id>_legal_context.md`)
        md_content = build_vlm_legal_context_markdown(video_id=video_id, q_rag=q_rag)
        md_path = contexts_dir / f"{q_id}_legal_context.md"
        with open(safe_win_path(md_path), "w", encoding="utf-8") as f:
            f.write(md_content)

        # 4C. Render 3-Panel Graph-RAG Dashboard (`outputs/visualizations/<question_id>_graph_rag_dashboard.png`)
        q_rag["_tensors"] = tensors
        viz_filename = f"{q_id}_graph_rag_dashboard.png"
        viz_path = viz_dir / viz_filename
        render_graph_rag_dashboard(video_id=video_id, q_rag=q_rag, save_path=viz_path)
        q_rag.pop("_tensors", None)

        q_rag["output_artifact_paths"] = {
            "full_768d_vectors_json": f"outputs/vectors/{q_id}_vectors.json",
            "pytorch_vectors_bundle": f"outputs/vectors/{video_id}_rag_vectors.pt",
            "vlm_legal_context_markdown": f"outputs/retrieved_contexts/{q_id}_legal_context.md",
            "graph_rag_dashboard_png": f"outputs/visualizations/{viz_filename}",
        }
        questions_rag_results.append(q_rag)

        top3_str = " | ".join(
            f"#{c['rank']}:{c['entity_id']}({c['scores']['final_rrf_graph_score']:.4f})"
            for c in q_rag["retrieved_legal_chunks"][:3]
        )
        print(
            f"  -> [{q_id}] Signs={visual_signals['visual_sign_codes']} | "
            f"Markings={visual_signals['visual_markings']} -> Top-3: {top3_str}"
        )

    # 5. Save PyTorch Tensor Bundle (`outputs/vectors/<video_id>_rag_vectors.pt`)
    pt_bundle_path = vectors_dir / f"{video_id}_rag_vectors.pt"
    torch.save(pt_vector_bundle, safe_win_path(pt_bundle_path))

    # 6. Write Master Video Phase 3 Output JSON (`outputs/<video_id>_phase3_rag_retrieval.json`)
    elapsed = round(time.time() - t0, 3)

    # Compute source distribution across all retrieved chunks
    source_dist: Dict[str, int] = {}
    for q_res in questions_rag_results:
        for c in q_res["retrieved_legal_chunks"]:
            s_id = c["source_id"]
            source_dist[s_id] = source_dist.get(s_id, 0) + 1

    phase3_master_payload = {
        "video_id": video_id,
        "phase": "Phase_3_Hybrid_Graph_RAG_Legal_Retrieval",
        "architecture": "3-Stage Hybrid Graph-RAG (Visual Entity Pinning + BM25Okapi/Dense-e5 RRF + 1-Hop Legal Knowledge Graph)",
        "rag_database_info": {
            "embedding_model": engine.embed_model_name,
            "embedding_dim": engine.embed_dim,
            "total_indexed_legal_nodes": engine.num_nodes,
            "bm25_vocab_size": engine.bm25_data["vocab_size"],
            "knowledge_graph_edges": engine.graph_data["num_edges"],
            "index_artifacts_dir": "src/Phase_3/Train/outputs",
        },
        "hyperparameters": {
            "top_k_retrieved_chunks": cfg.TOP_K_RETRIEVED_CHUNKS,
            "rrf_k": cfg.RRF_K,
            "visual_pinning_boost": cfg.VISUAL_PINNING_BOOST,
            "bm25_candidate_pool": cfg.BM25_CANDIDATE_POOL,
            "dense_candidate_pool": cfg.DENSE_CANDIDATE_POOL,
        },
        "inputs_summary": {
            "phase1_scenes_file": f"inputs/{video_id}_phase1_scenes.json",
            "phase1_tracks_file": f"inputs/{video_id}_phase1_tracks.json",
            "phase2_grounding_file": f"inputs/{video_id}_phase2_grounding.json",
            "questions_file": f"inputs/{video_id}_questions.json",
            "grounded_keyframes_dir": "inputs/grounded_keyframes",
            "active_crops_dir": "inputs/active_crops",
        },
        "outputs_summary": {
            "master_rag_json": f"outputs/{video_id}_phase3_rag_retrieval.json",
            "pytorch_vectors_bundle": f"outputs/vectors/{video_id}_rag_vectors.pt",
            "per_question_vectors_dir": "outputs/vectors",
            "retrieved_contexts_dir": "outputs/retrieved_contexts",
            "visualizations_dir": "outputs/visualizations",
            "retrieved_source_distribution": source_dist,
            "processing_time_sec": elapsed,
        },
        "questions_rag_retrieval": questions_rag_results,
    }

    master_out_path = outputs_dir / f"{video_id}_phase3_rag_retrieval.json"
    with open(safe_win_path(master_out_path), "w", encoding="utf-8") as f:
        json.dump(phase3_master_payload, f, ensure_ascii=False, indent=2)

    print(f"  -> Saved Phase 3 Master RAG JSON to: {master_out_path} ({elapsed:.2f}s)")
    return phase3_master_payload


# ==============================================================================
# 5. Main CLI Entrypoint
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="RoadBuddy AI - Phase 3 Inference (Hybrid Graph-RAG Legal Retrieval)"
    )
    parser.add_argument(
        "--videos",
        nargs="*",
        default=cfg.DEFAULT_TARGET_VIDEOS,
        help="List of video IDs to run Phase 3 Hybrid Graph-RAG inference on.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(cfg.PHASE3_INFERENCE_OUT_ROOT),
        help="Output root directory for Phase 3 inference results.",
    )
    args = parser.parse_args()

    # Deduplicate video list while preserving order
    target_videos: List[str] = []
    for v in args.videos:
        v_clean = v.strip()
        if v_clean and v_clean not in target_videos:
            target_videos.append(v_clean)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    engine = HybridGraphRAGInferenceEngine()

    summaries = []
    for video_id in target_videos:
        res = process_single_video(video_id=video_id, engine=engine, out_root=out_root)
        summaries.append({
            "video_id": video_id,
            "num_questions": len(res["questions_rag_retrieval"]),
            "source_dist": res["outputs_summary"]["retrieved_source_distribution"],
            "elapsed": res["outputs_summary"]["processing_time_sec"],
        })

    print("\n" + "=" * 85)
    print(f"[Phase 3 Inference Complete] Processed {len(summaries)} videos into: {out_root}")
    for s in summaries:
        print(
            f"  * {s['video_id']}: {s['num_questions']} questions | "
            f"Retrieved Sources={s['source_dist']} | Time={s['elapsed']:.2f}s"
        )
    print("=" * 85)


if __name__ == "__main__":
    main()
