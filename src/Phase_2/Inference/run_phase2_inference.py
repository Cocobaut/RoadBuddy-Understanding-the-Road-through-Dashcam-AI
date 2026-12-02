"""
RoadBuddy AI - Phase 2 Inference Pipeline: Keyframe Selection & Temporal Grounding
==================================================================================
Implements Specification Section 3 (Phase 2: Keyframe Selection & Temporal Grounding):
  1. Loads fine-tuned SigLIP 2 checkpoint from `src/Phase_2/Train/outputs/checkpoint/siglip2_best_hf`.
  2. Reads Phase 1 scene-level and track-level perceptual outputs from `Dataset/Dataset_Inference/Phase_1`
     along with the corresponding questions from `train.json` (or `public_test.json`).
  3. Organizes `Dataset/Dataset_Inference/Phase_2/<video_id>/` into:
       - `input/`:
           * `<video_id>.mp4` (source video clip)
           * `<video_id>_phase1_scenes.json` (Phase 1 Step 5 scene timeline & metadata)
           * `<video_id>_phase1_tracks.json` (Phase 1 Step 4 identified sign/light tracks & optimal crops)
           * `<video_id>_questions.json` (Questions & choices associated with this video)
       - `outputs/`:
           * `<video_id>_phase2_grounding.json` (Full temporal grounding scores S_t, S'_t, Top-K keyframes,
             active object crops, and accuracy metrics against ground-truth `support_frames`)
           * `keyframes/<question_id>/rank_<k>_frame_<idx>_<time>s.jpg` (Extracted high-res Top-K keyframes)
           * `crops/` (High-res active object crops linked to the grounded keyframes)
           * `visualizations/<question_id>_temporal_grounding.png` (S_t vs S'_t curve + Top-4 keyframe dashboard)
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

# Add current directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg


# ==============================================================================
# 1. File Copy & Windows Long-Path Utilities
# ==============================================================================
def safe_win_path(p: Path) -> str:
    """Handles Windows paths > 250 chars cleanly."""
    s = str(p.resolve())
    if os.name == "nt" and len(s) >= 245 and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def safe_copy_file(src: Path, dst: Path) -> None:
    """Binary copy supporting long Windows file paths."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_s = safe_win_path(src)
    dst_s = safe_win_path(dst)
    with open(src_s, "rb") as f_in, open(dst_s, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out, length=1024 * 1024)


def get_track_category(tr: Dict[str, Any]) -> str:
    """Normalizes category field across Phase 1 Step 4/5 track dicts."""
    return str(tr.get("class") or tr.get("category") or "traffic_sign")


def get_track_sign_code(tr: Dict[str, Any]) -> str:
    """Extracts sign code from Phase 1 Step 4/5 track dicts."""
    attrs = tr.get("attributes") or {}
    return str(
        attrs.get("code")
        or attrs.get("yolo_code")
        or tr.get("final_sign_code")
        or tr.get("yolo_code")
        or "UNKNOWN"
    )


# ==============================================================================
# 2. Question & Semantic Target Intent Parser
# ==============================================================================
def format_query_with_choices(q_item: Dict[str, Any]) -> str:
    """Formats question and choices identically to Phase 2 SigLIP 2 fine-tuning."""
    question_text = str(q_item.get("question", "")).strip()
    choices = q_item.get("choices", [])
    if choices:
        choices_joined = " | ".join(str(c).strip() for c in choices)
        return f"Câu hỏi: {question_text} Các lựa chọn: {choices_joined}"
    return f"Câu hỏi: {question_text}"


def analyze_question_semantic_intent(q_item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyzes a Vietnamese traffic question to identify which Phase 1 perceptual entities
    (warning signs, prohibitory signs, mandatory signs, guide signs, road markings,
    pedestrian crossings, lane change arrows, etc.) serve as temporal anchor events t_event.
    """
    q_only = str(q_item.get("question", "")).lower()

    intent = {
        "target_sign_categories": set(),
        "target_marking_types": set(),
        "mentions_pedestrian_crossing": False,
        "mentions_lane_change": False,
        "mentions_camera_surveillance": False,
        "mentions_prohibitory_red_circle": False,
        "mentions_warning_sign": False,
        "mentions_all_signs_summary": False,
        "prefer_clear_visibility_onset": False,
    }

    # Warning signs (Biển báo nguy hiểm / cảnh báo)
    if any(k in q_only for k in ["biển báo nguy hiểm", "biển cảnh báo", "giao nhau với đường ưu tiên", "tam giác"]):
        intent["target_sign_categories"].add("warning_sign")
        intent["mentions_warning_sign"] = True

    # Prohibitory signs (Biển báo cấm / hình tròn màu đỏ / cấm dừng đỗ / cấm đi ngược chiều)
    if any(k in q_only for k in ["biển báo cấm", "cấm dừng", "cấm đỗ", "hình tròn màu đỏ", "biển báo tròn", "biển báo phụ"]):
        intent["target_sign_categories"].add("prohibitory_sign")
        intent["mentions_prohibitory_red_circle"] = True

    # Mandatory signs (Biển hiệu lệnh / hướng phải đi)
    if any(k in q_only for k in ["biển hiệu lệnh", "hướng phải đi"]):
        intent["target_sign_categories"].add("mandatory_sign")

    # Camera / Guide signs
    if any(k in q_only for k in ["camera", "giám sát, xử phạt"]):
        intent["mentions_camera_surveillance"] = True
        intent["target_sign_categories"].update(["guide_sign", "prohibitory_sign", "auxiliary_sign"])

    # Group of signs across the whole video ("Các biển báo trong video thuộc các nhóm biển báo nào")
    if any(k in q_only for k in ["các biển báo trong video", "các nhóm biển báo nào", "những biển báo nào"]):
        intent["mentions_all_signs_summary"] = True
        intent["target_sign_categories"].update(["warning_sign", "prohibitory_sign", "mandatory_sign", "guide_sign"])

    # Pedestrian crossing (Vạch người đi bộ qua đường)
    if any(k in q_only for k in ["vạch kẻ đường dành cho người đi bộ", "nhường đường cho người đi bộ", "vạch người đi bộ"]):
        intent["mentions_pedestrian_crossing"] = True
        intent["target_marking_types"].add("pedestrian_crossing")
        intent["prefer_clear_visibility_onset"] = True

    # Lane change / turn right / lane markings
    if any(k in q_only for k in ["chuyển sang làn", "chuyển làn", "làn bên phải", "làn bên trái", "vạch kẻ phân làn"]):
        intent["mentions_lane_change"] = True
        intent["target_marking_types"].update([
            "white_dashed_lane_line",
            "arrow_straight_or_right",
            "bus_lane_marking",
            "pedestrian_crossing",
        ])
        intent["prefer_clear_visibility_onset"] = True

    # Approach to lane with red circle sign ahead ("đi vào làn đường có cắm biển báo hình tròn màu đỏ phía trước")
    if "phía trước" in q_only and "hình tròn màu đỏ" in q_only:
        intent["prefer_clear_visibility_onset"] = True

    # Fallback: if no specific category triggered, include all sign categories
    if not intent["target_sign_categories"] and not intent["target_marking_types"]:
        intent["target_sign_categories"].update(["warning_sign", "prohibitory_sign", "mandatory_sign", "guide_sign"])

    return intent


# ==============================================================================
# 3. Phase 1 Metadata & Video Frame Loader
# ==============================================================================
def load_questions_for_video(video_id: str) -> List[Dict[str, Any]]:
    """Finds all questions belonging to `video_id` in train.json (and public_test.json if any)."""
    matched_questions: List[Dict[str, Any]] = []
    for json_path, split_name in [
        (cfg.TRAIN_JSON_PATH, "train"),
        (cfg.PUBLIC_TEST_JSON_PATH, "public_test"),
    ]:
        if not json_path.exists():
            continue
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        for item in payload.get("data", []):
            v_path = str(item.get("video_path", ""))
            if Path(v_path).stem == video_id:
                item_copy = dict(item)
                item_copy["dataset_split"] = split_name
                matched_questions.append(item_copy)
    return matched_questions


def decode_sampled_video_frames(
    video_path: Path,
    scenes_data: Dict[str, Any],
    sign_det_data: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Decodes all sampled frames specified in Phase 1 scenes (`frame_indices`) directly
    from the source MP4 video, attaching scene-level and frame-level Phase 1 detections.
    """
    v_meta = scenes_data.get("video_metadata") or {}
    fps = float(v_meta.get("native_fps") or scenes_data.get("fps") or 30.0)
    width = int(v_meta.get("width") or scenes_data.get("width") or 2560)
    height = int(v_meta.get("height") or scenes_data.get("height") or 1440)
    scenes = scenes_data.get("scenes", [])

    # Build frame -> scene mapping and collect all sampled frame indices
    frame_to_scene: Dict[int, Dict[str, Any]] = {}
    sampled_indices: List[int] = []
    for sc in scenes:
        for f_idx in sc.get("frame_indices", []):
            f_idx_int = int(f_idx)
            if f_idx_int not in frame_to_scene:
                frame_to_scene[f_idx_int] = sc
                sampled_indices.append(f_idx_int)
    sampled_indices = sorted(set(sampled_indices))

    # Build frame -> sign detections lookup from Step 2.1 (`sign_tracks_summary[*].appearances`)
    frame_sign_dets: Dict[int, List[Dict[str, Any]]] = {}
    if sign_det_data:
        for tr_sum in sign_det_data.get("sign_tracks_summary", []):
            cat = str(tr_sum.get("class") or "traffic_sign")
            code = str(tr_sum.get("yolo_code") or "")
            tr_id = int(tr_sum.get("track_id", -1))
            for app in tr_sum.get("appearances", []):
                f_idx = int(app.get("frame_idx", -1))
                bbox_px = app.get("bbox_pixel")
                if not bbox_px and app.get("bbox_normalized"):
                    bn = app["bbox_normalized"]
                    bbox_px = [int(bn[0] * width), int(bn[1] * height), int(bn[2] * width), int(bn[3] * height)]
                frame_sign_dets.setdefault(f_idx, []).append({
                    "track_id": tr_id,
                    "category": cat,
                    "code": code,
                    "confidence": float(app.get("confidence", 0.0)),
                    "bbox": bbox_px or [],
                })

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {video_path}")

    sampled_set = set(sampled_indices)
    max_target_idx = max(sampled_indices) if sampled_indices else 0
    decoded_frames: List[Dict[str, Any]] = []

    curr_idx = 0
    while curr_idx <= max_target_idx:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        if curr_idx in sampled_set:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            sc = frame_to_scene[curr_idx]
            ts_range = sc.get("timestamp_range", [0.0, 0.0])
            timestamp_sec = round(curr_idx / fps, 4)

            # Collect scene-level road markings and tracked objects
            sc_markings = sc.get("road_markings", [])
            sc_tracked = sc.get("tracked_objects", [])

            decoded_frames.append({
                "frame_idx": curr_idx,
                "timestamp_sec": timestamp_sec,
                "scene_id": int(sc.get("scene_id", 0)),
                "scene_start_time": float(ts_range[0]) if len(ts_range) >= 1 else 0.0,
                "scene_end_time": float(ts_range[1]) if len(ts_range) >= 2 else 0.0,
                "ego_position": sc.get("ego_position", {}),
                "pil_image": pil_img,
                "bgr_image": frame_bgr,
                "sign_detections": frame_sign_dets.get(curr_idx, []),
                "scene_tracked_objects": sc_tracked,
                "road_markings": sc_markings,
            })
        curr_idx += 1

    cap.release()
    return decoded_frames


# ==============================================================================
# 4. SigLIP 2 Cross-Modal Embedding & Temporal Prior Regularization Engine
# ==============================================================================
class SigLIP2TemporalGrounder:
    """
    Phase 2 Engine implementing:
      1. Cross-Modal Embedding: S_t = cos(e_Q, e_{F_t}) blended with active object crop embeddings
      2. Temporal Prior Regularization: S'_t = S_t * P_prior(t | t_event, Phase_1)
      3. Top-K Keyframe Selection with Temporal Non-Maximum Suppression (NMS)
    """

    def __init__(self, checkpoint_dir: Path, device: Optional[str] = None):
        self.device = torch.device(device if device else ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.checkpoint_dir = checkpoint_dir

        print("=" * 80)
        print(f"[Phase 2 Inference] Loading Fine-Tuned SigLIP 2 from: {checkpoint_dir}")
        print(f"[Phase 2 Inference] Compute Device: {self.device}")
        print("=" * 80)

        self.processor = AutoProcessor.from_pretrained(str(checkpoint_dir), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(checkpoint_dir), local_files_only=True).to(self.device)
        self.model.eval()

        # Load training metadata from siglip2_training_metrics.json or siglip2_best.pt
        self.checkpoint_meta = {}
        metrics_json = cfg.PHASE2_CHECKPOINT_DIR / "siglip2_training_metrics.json"
        if metrics_json.exists():
            with open(metrics_json, "r", encoding="utf-8") as f:
                m_data = json.load(f)
            self.checkpoint_meta = {
                "best_epoch": m_data.get("best_epoch", 7),
                "best_val_mrr": m_data.get("best_val_mrr", 0.7961),
                "test_metrics": m_data.get("test_metrics", {}),
            }
            print(
                f"  -> Checkpoint Meta: Epoch {self.checkpoint_meta.get('best_epoch')} | "
                f"Val MRR: {self.checkpoint_meta.get('best_val_mrr', 0.0):.4f}"
            )

    @torch.no_grad()
    def encode_images(self, pil_images: List[Image.Image], batch_size: int = 24) -> torch.Tensor:
        """Encodes a list of PIL images into L2-normalized [N, D] embeddings."""
        if not pil_images:
            return torch.empty((0, 768), device=self.device)
        all_embeds = []
        for i in range(0, len(pil_images), batch_size):
            batch_imgs = pil_images[i : i + batch_size]
            inputs = self.processor(images=batch_imgs, return_tensors="pt").to(self.device)
            vision_out = self.model.vision_model(pixel_values=inputs["pixel_values"])
            embeds = F.normalize(vision_out.pooler_output.float(), p=2, dim=-1)
            all_embeds.append(embeds)
        return torch.cat(all_embeds, dim=0)

    @torch.no_grad()
    def encode_text(self, text: str) -> torch.Tensor:
        """Encodes a question/choice query string into an L2-normalized [1, D] embedding."""
        inputs = self.processor(
            text=[text],
            padding="max_length",
            max_length=cfg.MAX_TEXT_LEN,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        text_out = self.model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
        )
        return F.normalize(text_out.pooler_output.float(), p=2, dim=-1)

    def determine_event_anchors(
        self,
        q_item: Dict[str, Any],
        intent: Dict[str, Any],
        frames: List[Dict[str, Any]],
        tracks_data: Dict[str, Any],
        scenes_data: Dict[str, Any],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Determines the Phase 1 event timestamps `t_event` and matched tracks for a given question.
        Returns:
          - event_anchors: list of dicts `{t_event, sigma, weight, source, label, track_id}`
          - matched_tracks: list of relevant Phase 1 tracks for crop extraction
        """
        v_meta = scenes_data.get("video_metadata") or {}
        fps = float(v_meta.get("native_fps") or scenes_data.get("fps") or 30.0)
        tracks = tracks_data.get("identified_tracks") or tracks_data.get("tracks") or []
        scenes = scenes_data.get("scenes", [])

        event_anchors: List[Dict[str, Any]] = []
        matched_tracks: List[Dict[str, Any]] = []

        # 1. Check Identified Tracks from Phase 1 Step 4
        for tr in tracks:
            cat = get_track_category(tr)
            sign_code = get_track_sign_code(tr)
            best_frame_idx = int(tr.get("best_frame_idx", 0))
            best_t = float(tr.get("best_timestamp") or round(best_frame_idx / fps, 4))

            # Find temporal span of this track across scenes in Phase 1 Step 5
            track_scene_times = []
            for sc in scenes:
                ts_range = sc.get("timestamp_range", [0.0, 0.0])
                for obj in sc.get("tracked_objects", []):
                    if int(obj.get("track_id", -1)) == int(tr.get("track_id", -2)):
                        track_scene_times.append((float(ts_range[0]), float(ts_range[1])))

            t_onset = min((s[0] for s in track_scene_times), default=best_t)
            t_peak = best_t

            is_relevant = False
            if intent["mentions_all_signs_summary"]:
                is_relevant = True
            elif cat in intent["target_sign_categories"]:
                is_relevant = True

            if is_relevant:
                matched_tracks.append(tr)
                if intent["prefer_clear_visibility_onset"] and not intent["mentions_all_signs_summary"]:
                    # When approaching an intersection/lane/sign ahead ("phía trước"),
                    # anchor around the approach visibility window (between onset and peak)
                    t_approach = round(0.45 * t_onset + 0.55 * t_peak, 4)
                    event_anchors.append({
                        "t_event": t_approach,
                        "sigma": 1.05,
                        "weight": 1.0,
                        "source": f"track_{tr.get('track_id')}_approach",
                        "label": f"{sign_code} ({cat})",
                        "track_id": tr.get("track_id"),
                    })
                else:
                    # Standard sign question: anchor at the sharpest visibility timestamp best_t
                    t_center = round(0.15 * t_onset + 0.85 * t_peak, 4)
                    event_anchors.append({
                        "t_event": t_center,
                        "sigma": 0.90,
                        "weight": 1.0,
                        "source": f"track_{tr.get('track_id')}_best",
                        "label": f"{sign_code} ({cat})",
                        "track_id": tr.get("track_id"),
                    })

        # 2. If question asks about ALL signs in the video, also add a late-video summary anchor
        if intent["mentions_all_signs_summary"] and frames:
            max_t = frames[-1]["timestamp_sec"]
            event_anchors.append({
                "t_event": max_t,
                "sigma": 0.85,
                "weight": 0.95,
                "source": "video_completion_summary",
                "label": "Multi-sign summary horizon",
                "track_id": None,
            })

        # 3. Check Road Markings (Pedestrian Crossing / Lane Change Arrows) from Phase 1 scenes
        if intent["mentions_pedestrian_crossing"] or intent["mentions_lane_change"]:
            ped_times = []
            marking_times = []
            for fr in frames:
                for rm in fr.get("road_markings", []):
                    m_type = str(rm.get("type", ""))
                    if m_type == "pedestrian_crossing":
                        ped_times.append(fr["timestamp_sec"])
                    elif m_type in intent["target_marking_types"]:
                        marking_times.append(fr["timestamp_sec"])

            if ped_times:
                # Approach to pedestrian crossing ("khi tiến đến gần vạch kẻ đường dành cho người đi bộ")
                t_ped = float(np.percentile(ped_times, 45))
                event_anchors.append({
                    "t_event": round(t_ped, 4),
                    "sigma": 0.85,
                    "weight": 1.15,
                    "source": "phase1_road_marking_pedestrian_crossing",
                    "label": "pedestrian_crossing",
                    "track_id": None,
                })
            elif marking_times:
                t_mk = float(np.percentile(marking_times, 65))
                event_anchors.append({
                    "t_event": round(t_mk, 4),
                    "sigma": 1.05,
                    "weight": 1.0,
                    "source": "phase1_road_surface_markings",
                    "label": "lane_surface_marking",
                    "track_id": None,
                })

        # Fallback: if no specific track matched, include all tracks
        if not matched_tracks and tracks:
            matched_tracks = list(tracks)
            for tr in tracks:
                best_t = float(tr.get("best_timestamp") or round(int(tr.get("best_frame_idx", 0)) / fps, 4))
                event_anchors.append({
                    "t_event": best_t,
                    "sigma": cfg.GAUSSIAN_SIGMA_SEC,
                    "weight": 0.85,
                    "source": f"fallback_track_{tr.get('track_id')}",
                    "label": f"{get_track_sign_code(tr)} ({get_track_category(tr)})",
                    "track_id": tr.get("track_id"),
                })

        return event_anchors, matched_tracks

    def ground_question(
        self,
        q_item: Dict[str, Any],
        frames: List[Dict[str, Any]],
        frame_embeds: torch.Tensor,
        track_crop_embeds: Dict[int, torch.Tensor],
        tracks_data: Dict[str, Any],
        scenes_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Computes Cross-Modal Similarity S_t, Gaussian Temporal Prior Regularization S'_t,
        and selects Top-K keyframes with Temporal NMS.
        """
        query_str = format_query_with_choices(q_item)
        q_embed = self.encode_text(query_str)  # [1, D]

        # 1. Raw Cross-Modal Frame Similarity: S_t = cos(e_Q, e_{F_t})
        raw_cos_sims = torch.matmul(frame_embeds, q_embed.T).squeeze(-1).cpu().numpy()  # [T]

        # Min-max normalize raw cosine similarities into [0.55, 1.0] so the Gaussian Temporal Prior
        # and active Phase 1 object detections properly anchor the timeline without being drowned by border noise
        s_min, s_max = float(np.min(raw_cos_sims)), float(np.max(raw_cos_sims))
        if s_max - s_min > 1e-6:
            norm_s_t = 0.55 + 0.45 * ((raw_cos_sims - s_min) / (s_max - s_min))
        else:
            norm_s_t = np.ones_like(raw_cos_sims) * 0.75

        # 2. Parse Question Semantic Intent & Phase 1 Event Anchors t_event
        intent = analyze_question_semantic_intent(q_item)
        event_anchors, matched_tracks = self.determine_event_anchors(
            q_item=q_item,
            intent=intent,
            frames=frames,
            tracks_data=tracks_data,
            scenes_data=scenes_data,
        )

        # Compute ROI Crop Similarity boost for frames where matched tracks are active
        matched_track_ids = {int(tr["track_id"]) for tr in matched_tracks}
        track_crop_sim_map: Dict[int, float] = {}
        for tr_id, c_emb in track_crop_embeds.items():
            sim_val = float(torch.matmul(c_emb, q_embed.T).item())
            track_crop_sim_map[tr_id] = sim_val

        # Map scene_id -> active matched track IDs
        scene_active_tracks: Dict[int, List[int]] = {}
        for sc in scenes_data.get("scenes", []):
            sc_id = int(sc.get("scene_id", 0))
            active_ids = [
                int(obj["track_id"])
                for obj in sc.get("tracked_objects", [])
                if int(obj.get("track_id", -1)) in matched_track_ids
            ]
            scene_active_tracks[sc_id] = active_ids

        # 3. Compute Temporal Prior Regularization:
        #    S'_t = S_t * exp(-(t - t_event)^2 / (2 * sigma^2))
        timeline_records: List[Dict[str, Any]] = []
        s_prime_list: List[float] = []

        for idx, fr in enumerate(frames):
            t_sec = float(fr["timestamp_sec"])
            raw_st = float(raw_cos_sims[idx])
            scaled_st = float(norm_s_t[idx])

            # Pure Gaussian Temporal Decay across Phase 1 event anchors
            if event_anchors:
                gaussian_peaks = []
                for anc in event_anchors:
                    dt = t_sec - float(anc["t_event"])
                    sigma = float(anc["sigma"])
                    w = float(anc["weight"])
                    g_val = w * math.exp(-(dt * dt) / (2.0 * sigma * sigma))
                    gaussian_peaks.append(g_val)
                max_gaussian = max(gaussian_peaks)
                prior_weight = 0.20 + 0.80 * min(max_gaussian, 1.15)
            else:
                prior_weight = 1.0

            # Active track / detection density bonus in frame
            sc_id = int(fr["scene_id"])
            active_tr_ids = scene_active_tracks.get(sc_id, [])
            det_bonus = 1.0
            if active_tr_ids:
                det_bonus += 0.12 * min(len(active_tr_ids), 2)
            if intent["mentions_pedestrian_crossing"]:
                has_ped = any(rm.get("type") == "pedestrian_crossing" for rm in fr.get("road_markings", []))
                if has_ped:
                    det_bonus += 0.15

            s_prime = scaled_st * prior_weight * det_bonus
            s_prime_list.append(s_prime)

            timeline_records.append({
                "sample_order": idx,
                "frame_idx": int(fr["frame_idx"]),
                "timestamp_sec": round(t_sec, 4),
                "scene_id": sc_id,
                "raw_cosine_similarity_St": round(raw_st, 6),
                "normalized_St": round(scaled_st, 6),
                "gaussian_prior_weight": round(prior_weight, 6),
                "regularized_score_S_prime_t": round(s_prime, 6),
                "active_track_ids": active_tr_ids,
                "num_sign_detections": len(fr.get("sign_detections", [])),
                "road_markings": list({rm.get("type") for rm in fr.get("road_markings", []) if rm.get("type")}),
            })

        # 4. Top-K Keyframe Selection with Temporal Non-Maximum Suppression (NMS)
        sorted_indices = np.argsort(s_prime_list)[::-1]
        selected_orders: List[int] = []

        # If question spans multiple distinct events (e.g., multi-sign summary across early & late video),
        # ensure Top-K covers each distinct event anchor peak first, then fills by highest S'_t.
        if intent["mentions_all_signs_summary"] and len(event_anchors) >= 2:
            for anc in event_anchors:
                t_anc = float(anc["t_event"])
                window_candidates = [
                    i for i in sorted_indices
                    if abs(frames[int(i)]["timestamp_sec"] - t_anc) <= 0.75
                ]
                for cand in window_candidates:
                    cand_t = frames[int(cand)]["timestamp_sec"]
                    if all(abs(cand_t - frames[s]["timestamp_sec"]) >= cfg.MIN_TEMPORAL_NMS_SEC for s in selected_orders):
                        selected_orders.append(int(cand))
                        break
                if len(selected_orders) >= cfg.TOP_K_KEYFRAMES:
                    break

        for idx in sorted_indices:
            idx_int = int(idx)
            if idx_int in selected_orders:
                continue
            cand_t = frames[idx_int]["timestamp_sec"]
            if all(abs(cand_t - frames[s]["timestamp_sec"]) >= cfg.MIN_TEMPORAL_NMS_SEC for s in selected_orders):
                selected_orders.append(idx_int)
            if len(selected_orders) >= cfg.TOP_K_KEYFRAMES:
                break

        # Sort selected Top-K by regularized score S'_t descending
        selected_orders = sorted(selected_orders, key=lambda i: s_prime_list[i], reverse=True)

        # 5. Evaluate against Ground-Truth `support_frames` (if available in train.json)
        gt_support_frames = [float(x) for x in q_item.get("support_frames", [])]
        selected_timestamps = [frames[i]["timestamp_sec"] for i in selected_orders]

        eval_metrics = {}
        if gt_support_frames and selected_timestamps:
            top1_t = selected_timestamps[0]
            top1_err = min(abs(top1_t - gt_t) for gt_t in gt_support_frames)
            best_topk_err = min(
                abs(sel_t - gt_t)
                for sel_t in selected_timestamps
                for gt_t in gt_support_frames
            )
            covered_gt = sum(
                1 for gt_t in gt_support_frames
                if min(abs(sel_t - gt_t) for sel_t in selected_timestamps) <= 0.6
            )
            eval_metrics = {
                "ground_truth_support_frames_sec": [round(x, 4) for x in gt_support_frames],
                "top1_predicted_timestamp_sec": round(top1_t, 4),
                "top1_temporal_error_sec": round(top1_err, 4),
                "best_top4_temporal_error_sec": round(best_topk_err, 4),
                "hit_at_1_within_0_5s": bool(top1_err <= 0.5),
                "hit_at_1_within_1_0s": bool(top1_err <= 1.0),
                "hit_at_4_within_0_5s": bool(best_topk_err <= 0.5),
                "hit_at_4_within_1_0s": bool(best_topk_err <= 1.0),
                "support_frame_coverage_rate": round(covered_gt / len(gt_support_frames), 4),
            }

        return {
            "question_id": q_item.get("id"),
            "question": q_item.get("question"),
            "choices": q_item.get("choices", []),
            "ground_truth_answer": q_item.get("answer"),
            "formatted_siglip2_query": query_str,
            "semantic_intent": {
                "target_sign_categories": sorted(list(intent["target_sign_categories"])),
                "target_marking_types": sorted(list(intent["target_marking_types"])),
                "mentions_pedestrian_crossing": intent["mentions_pedestrian_crossing"],
                "mentions_lane_change": intent["mentions_lane_change"],
                "mentions_all_signs_summary": intent["mentions_all_signs_summary"],
                "prefer_clear_visibility_onset": intent["prefer_clear_visibility_onset"],
            },
            "phase1_event_anchors": event_anchors,
            "matched_phase1_tracks": [
                {
                    "track_id": tr.get("track_id"),
                    "category": get_track_category(tr),
                    "final_sign_code": get_track_sign_code(tr),
                    "best_frame_idx": tr.get("best_frame_idx"),
                    "best_timestamp": tr.get("best_timestamp"),
                    "best_crop_path": tr.get("best_crop_path"),
                    "crop_query_cosine_similarity": round(
                        track_crop_sim_map.get(int(tr.get("track_id", -1)), 0.0), 6
                    ),
                }
                for tr in matched_tracks
            ],
            "selected_order_indices": selected_orders,
            "evaluation_vs_support_frames": eval_metrics,
            "timeline_scores": timeline_records,
        }


# ==============================================================================
# 5. Visualization & High-Res Keyframe / Crop Exporter
# ==============================================================================
def draw_annotated_keyframe(frame_info: Dict[str, Any], rank: int, score_s_prime: float, score_st: float) -> np.ndarray:
    """Draws bounding boxes of detected signs/lights and an info banner onto the keyframe."""
    img_bgr = frame_info["bgr_image"].copy()
    h, w = img_bgr.shape[:2]

    # Draw bounding boxes from Phase 1 Step 2.1 detections (or scene tracked objects)
    dets = frame_info.get("sign_detections", [])
    if dets:
        for det in dets:
            bbox = det.get("bbox", [])
            if len(bbox) == 4:
                x1, y1, x2, y2 = [int(round(v)) for v in bbox]
                cat = str(det.get("category", "sign"))
                code = str(det.get("code", ""))
                conf = float(det.get("confidence", 0.0))
                color = (0, 215, 255) if "warning" in cat else ((0, 60, 255) if "prohibitory" in cat else (255, 180, 0))
                cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 4)
                label = f"{code} ({cat} {conf:.2f})" if code else f"{cat} ({conf:.2f})"
                cv2.putText(
                    img_bgr, label, (max(5, x1), max(58, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA
                )
    else:
        for obj in frame_info.get("scene_tracked_objects", []):
            bn = obj.get("bbox_normalized", [])
            if len(bn) == 4:
                x1, y1, x2, y2 = int(bn[0] * w), int(bn[1] * h), int(bn[2] * w), int(bn[3] * h)
                cat = get_track_category(obj)
                code = get_track_sign_code(obj)
                color = (0, 215, 255) if "warning" in cat else ((0, 60, 255) if "prohibitory" in cat else (255, 180, 0))
                cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 4)
                cv2.putText(
                    img_bgr, f"{code} ({cat})", (max(5, x1), max(58, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA
                )

    # Top overlay bar
    banner_txt = (
        f"Top-{rank} Keyframe | Frame #{frame_info['frame_idx']} (t={frame_info['timestamp_sec']:.2f}s) | "
        f"S'_t={score_s_prime:.3f} (Raw S_t={score_st:.3f})"
    )
    cv2.rectangle(img_bgr, (0, 0), (w, 52), (20, 20, 20), -1)
    cv2.putText(img_bgr, banner_txt, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 255, 180), 2, cv2.LINE_AA)
    return img_bgr


def render_temporal_grounding_dashboard(
    video_id: str,
    q_grounding: Dict[str, Any],
    frames: List[Dict[str, Any]],
    save_path: Path,
) -> None:
    """
    Renders a visual dashboard for the question:
      - Top subplot: Timeline curves of Normalized Cross-Modal Score S_t,
        Gaussian Temporal Prior, and Regularized Score S'_t, with vertical markers for
        Phase 1 Event Anchors t_event, Ground-Truth support_frames, and Top-4 Keyframes.
      - Bottom row: The Top-4 selected keyframes with their timestamps and scores.
    """
    timeline = q_grounding["timeline_scores"]
    times = [r["timestamp_sec"] for r in timeline]
    norm_st = [r["normalized_St"] for r in timeline]
    s_prime = [r["regularized_score_S_prime_t"] for r in timeline]
    prior_w = [r["gaussian_prior_weight"] for r in timeline]

    selected_orders = q_grounding["selected_order_indices"]
    gt_times = q_grounding.get("evaluation_vs_support_frames", {}).get("ground_truth_support_frames_sec", [])
    anchors = q_grounding.get("phase1_event_anchors", [])

    fig = plt.figure(figsize=(16, 9), dpi=130)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1.0], hspace=0.32, wspace=0.15)

    # Top Timeline Axis
    ax_curve = fig.add_subplot(gs[0, :])
    ax_curve.plot(times, norm_st, "--", color="#3b82f6", linewidth=1.8, alpha=0.8, label="Cross-Modal Similarity $S_t$ (SigLIP 2)")
    ax_curve.plot(times, prior_w, ":", color="#f59e0b", linewidth=1.8, alpha=0.85, label="Gaussian Temporal Prior $\\mathcal{P}_{prior}(t | t_{event})$")
    ax_curve.plot(times, s_prime, "-o", color="#10b981", linewidth=2.5, markersize=4, label="Regularized Score $S'_t = S_t \\cdot \\exp(-(t - t_{event})^2 / 2\\sigma^2)$")

    # Mark Phase 1 event anchors
    for i, anc in enumerate(anchors):
        ax_curve.axvline(
            anc["t_event"], color="#f59e0b", linestyle="-.", linewidth=1.5, alpha=0.75,
            label=f"Phase 1 Anchor $t_{{event}}$ ({anc['label']})" if i == 0 else None,
        )

    # Mark Ground-Truth support_frames
    for i, gt_t in enumerate(gt_times):
        ax_curve.axvline(
            gt_t, color="#ef4444", linestyle="-", linewidth=2.2, alpha=0.9,
            label=f"GT support_frame ({gt_t:.2f}s)" if i == 0 else None,
        )

    # Highlight Top-K selected keyframes
    for rank_idx, ord_idx in enumerate(selected_orders, start=1):
        t_sel = timeline[ord_idx]["timestamp_sec"]
        val_sel = timeline[ord_idx]["regularized_score_S_prime_t"]
        ax_curve.scatter(
            [t_sel], [val_sel], color="#dc2626" if rank_idx == 1 else "#7c3aed",
            s=110, zorder=6, edgecolors="white", linewidth=1.5
        )
        ax_curve.annotate(
            f"Top-{rank_idx}\n({t_sel:.2f}s)",
            xy=(t_sel, val_sel),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#111827",
            bbox=dict(boxstyle="round,pad=0.2", fc="#fef08a" if rank_idx == 1 else "#e9d5ff", ec="#6b7280", lw=0.8),
        )

    q_id = q_grounding["question_id"]
    q_text = q_grounding["question"]
    ax_curve.set_title(
        f"[{video_id}] Question {q_id}: {q_text}",
        fontsize=11.5, fontweight="bold", pad=10
    )
    ax_curve.set_xlabel("Video Timeline (seconds)", fontsize=10)
    ax_curve.set_ylabel("Grounding Score", fontsize=10)
    ax_curve.grid(True, linestyle="--", alpha=0.35)
    ax_curve.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

    # Bottom Row: Top-4 Keyframes
    for k in range(4):
        ax_img = fig.add_subplot(gs[1, k])
        if k < len(selected_orders):
            ord_idx = selected_orders[k]
            fr = frames[ord_idx]
            rec = timeline[ord_idx]
            annot_bgr = draw_annotated_keyframe(
                fr, rank=k + 1,
                score_s_prime=rec["regularized_score_S_prime_t"],
                score_st=rec["raw_cosine_similarity_St"],
            )
            annot_rgb = cv2.cvtColor(annot_bgr, cv2.COLOR_BGR2RGB)
            ax_img.imshow(annot_rgb)
            ax_img.set_title(
                f"Top-{k+1}: Frame #{fr['frame_idx']} | t={fr['timestamp_sec']:.2f}s\n"
                f"S'_t={rec['regularized_score_S_prime_t']:.3f} | S_t={rec['raw_cosine_similarity_St']:.3f}",
                fontsize=9.5, fontweight="bold"
            )
        ax_img.axis("off")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(safe_win_path(save_path), bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# 6. Per-Video Phase 2 Pipeline Execution
# ==============================================================================
def process_single_video(
    video_id: str,
    grounder: SigLIP2TemporalGrounder,
    out_root: Path,
) -> Dict[str, Any]:
    """
    Runs the complete Phase 2 inference workflow for `video_id` and populates:
      Dataset/Dataset_Inference/Phase_2/<video_id>/
        ├── input/
        │   ├── <video_id>.mp4
        │   ├── <video_id>_phase1_scenes.json
        │   ├── <video_id>_phase1_tracks.json
        │   └── <video_id>_questions.json
        └── outputs/
            ├── <video_id>_phase2_grounding.json
            ├── keyframes/<question_id>/...
            ├── crops/...
            └── visualizations/<question_id>_temporal_grounding.png
    """
    t0 = time.time()
    print("\n" + "-" * 80)
    print(f"[Phase 2 Inference] Processing Video: {video_id}")
    print("-" * 80)

    # 1. Locate Phase 1 Artifacts
    step5_json_path = cfg.PHASE1_STEP5_SCENES_DIR / video_id / f"{video_id}.json"
    step4_json_path = cfg.PHASE1_STEP4_TRACKS_DIR / video_id / f"{video_id}_4.4_regex_rule_parsing.json"
    step2_sign_path = cfg.PHASE1_STEP2_SIGN_DET_DIR / video_id / f"{video_id}_2.1_traffic_sign_detection.json"

    if not step5_json_path.exists():
        raise FileNotFoundError(f"Phase 1 Step 5 JSON not found: {step5_json_path}")

    with open(step5_json_path, "r", encoding="utf-8") as f:
        scenes_data = json.load(f)

    tracks_data = {"identified_tracks": []}
    if step4_json_path.exists():
        with open(step4_json_path, "r", encoding="utf-8") as f:
            tracks_data = json.load(f)

    sign_det_data = None
    if step2_sign_path.exists():
        with open(step2_sign_path, "r", encoding="utf-8") as f:
            sign_det_data = json.load(f)

    source_video_path = Path(scenes_data.get("video_path", ""))
    if not source_video_path.exists():
        source_video_path = cfg.DATASET_RAW_ROOT / "train" / "videos" / f"{video_id}.mp4"
    if not source_video_path.exists():
        raise FileNotFoundError(f"Source video file not found for {video_id}: {source_video_path}")

    # 2. Load corresponding questions from train.json / public_test.json
    questions = load_questions_for_video(video_id)
    print(f"  -> Found {len(questions)} questions in train.json for {video_id}")

    # 3. Create `<video_id>/input/` and `<video_id>/outputs/` folders
    video_out_dir = out_root / video_id
    input_dir = video_out_dir / "input"
    outputs_dir = video_out_dir / "outputs"
    keyframes_dir = outputs_dir / "keyframes"
    crops_dir = outputs_dir / "crops"
    viz_dir = outputs_dir / "visualizations"

    for d in [input_dir, outputs_dir, keyframes_dir, crops_dir, viz_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 4. Populate `input/` directory (video + Phase 1 results + questions)
    dst_video_path = input_dir / f"{video_id}.mp4"
    if not dst_video_path.exists():
        safe_copy_file(source_video_path, dst_video_path)

    dst_phase1_scenes = input_dir / f"{video_id}_phase1_scenes.json"
    safe_copy_file(step5_json_path, dst_phase1_scenes)

    dst_phase1_tracks = input_dir / f"{video_id}_phase1_tracks.json"
    if step4_json_path.exists():
        safe_copy_file(step4_json_path, dst_phase1_tracks)

    dst_questions_path = input_dir / f"{video_id}_questions.json"
    with open(safe_win_path(dst_questions_path), "w", encoding="utf-8") as f:
        json.dump(
            {
                "video_id": video_id,
                "source_video_file": f"input/{video_id}.mp4",
                "phase1_scenes_file": f"input/{video_id}_phase1_scenes.json",
                "phase1_tracks_file": f"input/{video_id}_phase1_tracks.json",
                "num_questions": len(questions),
                "questions": questions,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # 5. Decode sampled frames and compute SigLIP 2 Vision Embeddings
    frames = decode_sampled_video_frames(
        video_path=source_video_path,
        scenes_data=scenes_data,
        sign_det_data=sign_det_data,
    )
    v_meta = scenes_data.get("video_metadata") or {}
    identified_tracks = tracks_data.get("identified_tracks") or tracks_data.get("tracks") or []
    print(
        f"  -> Decoded {len(frames)} sampled frames across {len(scenes_data.get('scenes', []))} Phase 1 scenes "
        f"| {len(identified_tracks)} identified Phase 1 sign tracks"
    )

    pil_frames = [fr["pil_image"] for fr in frames]
    frame_embeds = grounder.encode_images(pil_frames)

    # 6. Copy Phase 1 Optimal Object Crops into `outputs/crops/` and encode crop embeddings
    track_crop_embeds: Dict[int, torch.Tensor] = {}
    exported_crops_info: List[Dict[str, Any]] = []

    fps = float(v_meta.get("native_fps") or 30.0)
    for tr in identified_tracks:
        tr_id = int(tr.get("track_id", -1))
        crop_src = Path(str(tr.get("best_crop_path", "")))
        sign_code = get_track_sign_code(tr)
        cat = get_track_category(tr)
        best_f_idx = int(tr.get("best_frame_idx", 0))
        best_ts = float(tr.get("best_timestamp") or round(best_f_idx / fps, 4))

        if crop_src.exists():
            crop_filename = f"track_{tr_id:02d}_{sign_code}_frame_{best_f_idx:04d}.jpg"
            crop_dst = crops_dir / crop_filename
            safe_copy_file(crop_src, crop_dst)

            crop_pil = Image.open(safe_win_path(crop_src)).convert("RGB")
            c_emb = grounder.encode_images([crop_pil])
            track_crop_embeds[tr_id] = c_emb

            attrs = tr.get("attributes") or {}
            exported_crops_info.append({
                "track_id": tr_id,
                "category": cat,
                "final_sign_code": sign_code,
                "best_frame_idx": best_f_idx,
                "timestamp_sec": best_ts,
                "confidence": attrs.get("max_yolo_confidence") or attrs.get("optimal_score_S"),
                "sharpness_score": attrs.get("sharpness_score"),
                "ocr_text": tr.get("ocr_text", ""),
                "crop_relative_path": f"outputs/crops/{crop_filename}",
            })

    # 7. Run Temporal Grounding & Top-K Keyframe Selection for each question
    question_grounding_results: List[Dict[str, Any]] = []

    for q_item in questions:
        q_id = str(q_item.get("id", "unknown_q"))
        q_res = grounder.ground_question(
            q_item=q_item,
            frames=frames,
            frame_embeds=frame_embeds,
            track_crop_embeds=track_crop_embeds,
            tracks_data=tracks_data,
            scenes_data=scenes_data,
        )

        # Save Top-K keyframe images (clean + annotated) for this question
        q_kf_dir = keyframes_dir / q_id
        q_kf_dir.mkdir(parents=True, exist_ok=True)

        top_k_keyframes_payload: List[Dict[str, Any]] = []
        for rank_idx, ord_idx in enumerate(q_res["selected_order_indices"], start=1):
            fr = frames[ord_idx]
            rec = q_res["timeline_scores"][ord_idx]
            f_idx = fr["frame_idx"]
            t_sec = fr["timestamp_sec"]

            raw_kf_name = f"rank_{rank_idx}_frame_{f_idx:04d}_{t_sec:.2f}s.jpg"
            annot_kf_name = f"rank_{rank_idx}_frame_{f_idx:04d}_{t_sec:.2f}s_annotated.jpg"

            raw_kf_path = q_kf_dir / raw_kf_name
            annot_kf_path = q_kf_dir / annot_kf_name

            # Save clean high-res RGB frame
            fr["pil_image"].save(safe_win_path(raw_kf_path), quality=95)

            # Save annotated frame with Phase 1 bounding boxes & scores
            annot_bgr = draw_annotated_keyframe(
                fr,
                rank=rank_idx,
                score_s_prime=rec["regularized_score_S_prime_t"],
                score_st=rec["raw_cosine_similarity_St"],
            )
            cv2.imwrite(safe_win_path(annot_kf_path), annot_bgr)

            top_k_keyframes_payload.append({
                "rank": rank_idx,
                "frame_idx": f_idx,
                "timestamp_sec": t_sec,
                "scene_id": fr["scene_id"],
                "regularized_score_S_prime_t": rec["regularized_score_S_prime_t"],
                "raw_cosine_similarity_St": rec["raw_cosine_similarity_St"],
                "gaussian_prior_weight": rec["gaussian_prior_weight"],
                "active_track_ids": rec["active_track_ids"],
                "road_markings": rec["road_markings"],
                "keyframe_image_path": f"outputs/keyframes/{q_id}/{raw_kf_name}",
                "annotated_keyframe_path": f"outputs/keyframes/{q_id}/{annot_kf_name}",
            })

        # Render Temporal Grounding Visualization Dashboard
        viz_filename = f"{q_id}_temporal_grounding.png"
        viz_path = viz_dir / viz_filename
        render_temporal_grounding_dashboard(
            video_id=video_id,
            q_grounding=q_res,
            frames=frames,
            save_path=viz_path,
        )

        q_res_clean = {
            "question_id": q_res["question_id"],
            "question": q_res["question"],
            "choices": q_res["choices"],
            "ground_truth_answer": q_res["ground_truth_answer"],
            "formatted_siglip2_query": q_res["formatted_siglip2_query"],
            "semantic_intent": q_res["semantic_intent"],
            "phase1_event_anchors": q_res["phase1_event_anchors"],
            "matched_phase1_tracks": q_res["matched_phase1_tracks"],
            "top_k_keyframes": top_k_keyframes_payload,
            "evaluation_vs_support_frames": q_res["evaluation_vs_support_frames"],
            "visualization_dashboard_path": f"outputs/visualizations/{viz_filename}",
            "timeline_scores": q_res["timeline_scores"],
        }
        question_grounding_results.append(q_res_clean)

        ev = q_res["evaluation_vs_support_frames"]
        print(
            f"  -> [{q_id}] GT support_frames={ev.get('ground_truth_support_frames_sec')} | "
            f"Top-1 Pred={ev.get('top1_predicted_timestamp_sec')}s (err={ev.get('top1_temporal_error_sec')}s) | "
            f"Best Top-4 Err={ev.get('best_top4_temporal_error_sec')}s"
        )

    # 8. Aggregate Video-Level Summary & Write `outputs/<video_id>_phase2_grounding.json`
    elapsed = round(time.time() - t0, 3)
    hit1_list = [
        q["evaluation_vs_support_frames"].get("hit_at_1_within_1_0s", False)
        for q in question_grounding_results
        if q.get("evaluation_vs_support_frames")
    ]
    hit4_list = [
        q["evaluation_vs_support_frames"].get("hit_at_4_within_0_5s", False)
        for q in question_grounding_results
        if q.get("evaluation_vs_support_frames")
    ]
    mean_top1_err = float(
        np.mean([
            q["evaluation_vs_support_frames"]["top1_temporal_error_sec"]
            for q in question_grounding_results
            if q.get("evaluation_vs_support_frames")
        ])
    ) if question_grounding_results else 0.0
    mean_top4_err = float(
        np.mean([
            q["evaluation_vs_support_frames"]["best_top4_temporal_error_sec"]
            for q in question_grounding_results
            if q.get("evaluation_vs_support_frames")
        ])
    ) if question_grounding_results else 0.0

    phase2_output_payload = {
        "video_id": video_id,
        "phase": "Phase_2_Keyframe_Selection_And_Temporal_Grounding",
        "model_checkpoint": str(cfg.SIGLIP2_HF_DIR.relative_to(cfg.PROJECT_ROOT)).replace("\\", "/"),
        "checkpoint_training_meta": grounder.checkpoint_meta,
        "video_metadata": {
            "native_fps": v_meta.get("native_fps", 30.0),
            "sampling_fps": v_meta.get("sampling_fps", 12.0),
            "width": v_meta.get("width", 2560),
            "height": v_meta.get("height", 1440),
            "total_raw_frames": v_meta.get("total_raw_frames", 180),
            "duration_sec": v_meta.get("duration_sec", 6.0),
            "num_phase1_scenes": len(scenes_data.get("scenes", [])),
            "num_sampled_frames": len(frames),
            "num_identified_tracks": len(identified_tracks),
        },
        "hyperparameters": {
            "top_k_keyframes": cfg.TOP_K_KEYFRAMES,
            "min_temporal_nms_sec": cfg.MIN_TEMPORAL_NMS_SEC,
            "gaussian_sigma_sec": cfg.GAUSSIAN_SIGMA_SEC,
        },
        "input_files": {
            "video": f"input/{video_id}.mp4",
            "phase1_scenes": f"input/{video_id}_phase1_scenes.json",
            "phase1_tracks": f"input/{video_id}_phase1_tracks.json",
            "questions": f"input/{video_id}_questions.json",
        },
        "active_object_crops": exported_crops_info,
        "video_grounding_metrics": {
            "num_questions": len(question_grounding_results),
            "hit_at_1_within_1_0s_rate": round(sum(hit1_list) / max(len(hit1_list), 1), 4),
            "hit_at_4_within_0_5s_rate": round(sum(hit4_list) / max(len(hit4_list), 1), 4),
            "mean_top1_temporal_error_sec": round(mean_top1_err, 4),
            "mean_best_top4_temporal_error_sec": round(mean_top4_err, 4),
            "processing_time_sec": elapsed,
        },
        "questions_grounding": question_grounding_results,
    }

    out_json_path = outputs_dir / f"{video_id}_phase2_grounding.json"
    with open(safe_win_path(out_json_path), "w", encoding="utf-8") as f:
        json.dump(phase2_output_payload, f, ensure_ascii=False, indent=2)

    print(f"  -> Saved Phase 2 output JSON to: {out_json_path} ({elapsed:.2f}s)")
    return phase2_output_payload


# ==============================================================================
# 7. Main CLI Entrypoint
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="RoadBuddy AI - Phase 2 Inference (Keyframe Selection & Temporal Grounding)"
    )
    parser.add_argument(
        "--videos",
        nargs="*",
        default=cfg.DEFAULT_TARGET_VIDEOS,
        help="List of video IDs from Dataset/Dataset_Inference/Phase_1 to run Phase 2 inference on.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(cfg.PHASE2_INFERENCE_OUT_ROOT),
        help="Output directory for Phase 2 inference results.",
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

    grounder = SigLIP2TemporalGrounder(checkpoint_dir=cfg.SIGLIP2_HF_DIR)

    all_video_summaries = []
    for video_id in target_videos:
        res = process_single_video(video_id=video_id, grounder=grounder, out_root=out_root)
        all_video_summaries.append({
            "video_id": video_id,
            "input_folder": f"{video_id}/input",
            "outputs_folder": f"{video_id}/outputs",
            "phase2_grounding_json": f"{video_id}/outputs/{video_id}_phase2_grounding.json",
            "metrics": res["video_grounding_metrics"],
        })

    print("\n" + "=" * 80)
    print(f"[Phase 2 Inference Complete] Processed {len(all_video_summaries)} videos into: {out_root}")
    for s in all_video_summaries:
        m = s["metrics"]
        print(
            f"  * {s['video_id']}: {m['num_questions']} questions | "
            f"Hit@1(<=1.0s)={m['hit_at_1_within_1_0s_rate']*100:.1f}% | "
            f"Hit@4(<=0.5s)={m['hit_at_4_within_0_5s_rate']*100:.1f}% | "
            f"Mean Top-1 Err={m['mean_top1_temporal_error_sec']:.3f}s | "
            f"Mean Top-4 Err={m['mean_best_top4_temporal_error_sec']:.3f}s"
        )
    print("=" * 80)


if __name__ == "__main__":
    main()
