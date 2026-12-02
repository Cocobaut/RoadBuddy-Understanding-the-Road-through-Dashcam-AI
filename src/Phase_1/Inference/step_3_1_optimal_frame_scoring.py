"""
RoadBuddy AI - Phase 1 Inference: Sub-Step 3.1 (3.1_optimal_frame_scoring)
==========================================================================
Evaluates quality score S(f) across all appearances of each traffic sign (2.1)
and traffic light (2.2) track:
  S(f) = alpha * (Area(B_f) / max_Area) + (1 - alpha) * (LaplacianVar(I_Bf) / max_LaplacianVar)
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from tqdm import tqdm

from config import (
    OPTIMAL_SCORE_ALPHA,
    STEP_2_1_DIR,
    STEP_2_2_DIR,
    STEP_3_1_DIR,
    ensure_output_directories,
    get_substep_json_path,
)
from visualizer import decode_specific_frames, visualize_step_3_1

STEP_ID = "3.1"
STEP_NAME = "3.1_optimal_frame_scoring"
STEP_DESCRIPTION = "Chấm điểm chất lượng khung hình tối ưu S(f) kết hợp Diện tích bbox & Độ sắc nét Laplacian"


def compute_laplacian_sharpness(crop_bgr: np.ndarray) -> float:
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)


def score_tracks_for_video(
    data_2_1: Dict[str, Any],
    data_2_2: Optional[Dict[str, Any]],
    alpha: float = OPTIMAL_SCORE_ALPHA,
    frames_cache: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[str, Any]:
    video_path = Path(data_2_1["video_path"])
    combined_tracks = list(data_2_1.get("sign_tracks_summary", []))
    if data_2_2:
        combined_tracks.extend(data_2_2.get("light_tracks_summary", []))

    needed_frames = [int(app["frame_idx"]) for tr in combined_tracks for app in tr.get("appearances", [])]
    f_map = decode_specific_frames(video_path, needed_frames, frames_cache)

    scored_tracks: List[Dict[str, Any]] = []
    for tr in combined_tracks:
        tid = int(tr["track_id"])
        apps = tr.get("appearances", [])
        if not apps:
            continue

        raw_metrics: List[Dict[str, Any]] = []
        for app in apps:
            f_idx = int(app["frame_idx"])
            x1, y1, x2, y2 = app["bbox_pixel"]
            area = float(max(1, x2 - x1) * max(1, y2 - y1))
            frame_bgr = f_map.get(f_idx)
            if frame_bgr is not None:
                h_i, w_i = frame_bgr.shape[:2]
                crop = frame_bgr[max(0, y1) : min(h_i, y2), max(0, x1) : min(w_i, x2)]
                sharpness = compute_laplacian_sharpness(crop)
            else:
                sharpness = 0.0
            raw_metrics.append({**app, "area_pixels": round(area, 2), "sharpness_score": sharpness})

        max_area = max((m["area_pixels"] for m in raw_metrics), default=1.0) or 1.0
        max_sharp = max((m["sharpness_score"] for m in raw_metrics), default=1.0) or 1.0
        for m in raw_metrics:
            m["optimal_score_S"] = round(float(alpha * (m["area_pixels"] / max_area) + (1.0 - alpha) * (m["sharpness_score"] / max_sharp)), 4)

        ranked = sorted(raw_metrics, key=lambda x: (x["optimal_score_S"], x["confidence"]), reverse=True)
        best = ranked[0]
        scored_tracks.append(
            {
                "track_id": tid,
                "branch_source": tr["branch_source"],
                "class": tr["class"],
                "yolo_code": tr["yolo_code"],
                "max_yolo_confidence": tr.get("max_confidence", best["confidence"]),
                "yolo_confident": tr.get("yolo_confident", True),
                "num_appearances": len(raw_metrics),
                "best_frame_idx": best["frame_idx"],
                "best_sampled_idx": best["sampled_idx"],
                "best_timestamp": best["timestamp"],
                "best_bbox_normalized": best["bbox_normalized"],
                "best_bbox_pixel": best["bbox_pixel"],
                "best_area_pixels": best["area_pixels"],
                "best_sharpness_score": best["sharpness_score"],
                "best_optimal_score_S": best["optimal_score_S"],
                "ranked_appearances": ranked,
                "all_scored_appearances": raw_metrics,
            }
        )

    return {
        "step_id": STEP_ID,
        "step_name": STEP_NAME,
        "step_description": STEP_DESCRIPTION,
        "video_id": data_2_1["video_id"],
        "video_filename": data_2_1["video_filename"],
        "video_path": data_2_1["video_path"],
        "video_metadata": data_2_1["video_metadata"],
        "alpha": alpha,
        "total_scored_tracks": len(scored_tracks),
        "scored_tracks": scored_tracks,
    }


def run_step_3_1(
    step_2_1_dir: Path = STEP_2_1_DIR,
    step_2_2_dir: Path = STEP_2_2_DIR,
    output_dir: Path = STEP_3_1_DIR,
    alpha: float = OPTIMAL_SCORE_ALPHA,
    limit: Optional[int] = None,
    video_name: Optional[str] = None,
    overwrite: bool = False,
    visualize: bool = True,
    frames_cache_by_vid: Optional[Dict[str, Dict[int, np.ndarray]]] = None,
) -> List[Path]:
    ensure_output_directories(output_dir.parent)
    output_dir.mkdir(parents=True, exist_ok=True)

    if video_name:
        vid = Path(video_name).stem
        p = get_substep_json_path(step_2_1_dir, vid)
        in_files = [p] if p.exists() else []
    else:
        in_files = sorted(step_2_1_dir.rglob(f"*_{step_2_1_dir.name}.json"))

    if limit is not None and limit > 0:
        in_files = in_files[:limit]
    if not in_files:
        raise FileNotFoundError(f"No Step 2.1 JSON files found in {step_2_1_dir}")

    print(f"\n[{STEP_ID}] {STEP_NAME} — {STEP_DESCRIPTION}")
    saved_files: List[Path] = []
    t0 = time.time()

    for p_in in tqdm(in_files, desc=f"[Step {STEP_ID}: Optimal Frame Scoring]"):
        with open(p_in, "r", encoding="utf-8") as f:
            d_2_1 = json.load(f)
        vid_id = d_2_1["video_id"]
        p_2_2 = get_substep_json_path(step_2_2_dir, vid_id)
        d_2_2 = json.load(open(p_2_2, "r", encoding="utf-8")) if p_2_2.exists() else None

        out_json = get_substep_json_path(output_dir, vid_id)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        vis_folder = out_json.parent / "visualization"

        f_cache = frames_cache_by_vid.get(vid_id) if frames_cache_by_vid else None
        if out_json.exists() and not overwrite:
            with open(out_json, "r", encoding="utf-8") as f:
                d_3_1 = json.load(f)
        else:
            d_3_1 = score_tracks_for_video(d_2_1, d_2_2, alpha=alpha, frames_cache=f_cache)
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(d_3_1, f, indent=2, ensure_ascii=False)

        if visualize and (overwrite or not (vis_folder / "3.1_optimal_frame_scoring_summary.jpg").exists()):
            visualize_step_3_1(d_3_1, vis_folder)

        saved_files.append(out_json)

    print(f"  -> Completed {STEP_NAME} ({len(saved_files)} video(s)) in {time.time() - t0:.2f}s")
    return saved_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Step {STEP_ID}: {STEP_NAME}")
    parser.add_argument("--step-2-1-dir", type=Path, default=STEP_2_1_DIR)
    parser.add_argument("--step-2-2-dir", type=Path, default=STEP_2_2_DIR)
    parser.add_argument("--output-dir", type=Path, default=STEP_3_1_DIR)
    parser.add_argument("--alpha", type=float, default=OPTIMAL_SCORE_ALPHA)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_step_3_1(args.step_2_1_dir, args.step_2_2_dir, args.output_dir, args.alpha, args.limit, args.video, args.overwrite)
