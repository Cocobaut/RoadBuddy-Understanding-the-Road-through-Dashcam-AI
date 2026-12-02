"""
RoadBuddy AI - Phase 1 Inference: Sub-Step 3.2 (3.2_optimal_crop_extraction)
============================================================================
Extracts and saves the Top-K (`K=2`) sharpest padded high-resolution crops
per `track_id` into `<3.2_optimal_crop_extraction>/<video_id>/crops/`.
"""

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from config import (
    CROP_PADDING_RATIO,
    STEP_3_1_DIR,
    STEP_3_2_DIR,
    TOP_K_CROPS_PER_TRACK,
    ensure_output_directories,
    get_substep_json_path,
)
from visualizer import decode_specific_frames, visualize_step_3_2

STEP_ID = "3.2"
STEP_NAME = "3.2_optimal_crop_extraction"
STEP_DESCRIPTION = "Trích xuất Top-K ảnh crop độ phân giải cao sắc nét nhất cho từng Track"


def extract_padded_crop(frame_bgr: np.ndarray, bbox_pixel: List[int], pad_ratio: float = CROP_PADDING_RATIO) -> Tuple[np.ndarray, List[int]]:
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_pixel
    pad_x = int(round(max(1, x2 - x1) * pad_ratio))
    pad_y = int(round(max(1, y2 - y1) * pad_ratio))
    cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    cx2, cy2 = min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)
    if cx2 <= cx1 or cy2 <= cy1:
        return np.zeros((16, 16, 3), dtype=np.uint8), [0, 0, 16, 16]
    return frame_bgr[cy1:cy2, cx1:cx2].copy(), [cx1, cy1, cx2, cy2]


def extract_top_crops_for_video(
    data_3_1: Dict[str, Any],
    output_dir: Path,
    top_k: int = TOP_K_CROPS_PER_TRACK,
    frames_cache: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[str, Any]:
    vid_id = data_3_1["video_id"]
    video_path = Path(data_3_1["video_path"])
    scored_tracks = data_3_1.get("scored_tracks", [])

    crops_dir = output_dir / vid_id / "crops"
    if crops_dir.exists():
        shutil.rmtree(crops_dir)
    crops_dir.mkdir(parents=True, exist_ok=True)

    needed_frames = [
        int(sel["frame_idx"])
        for tr in scored_tracks
        for sel in tr.get("ranked_appearances", [])[: max(1, top_k)]
    ]
    f_map = decode_specific_frames(video_path, needed_frames, frames_cache)

    extracted_tracks: List[Dict[str, Any]] = []
    for tr in scored_tracks:
        tid = int(tr["track_id"])
        selected = tr.get("ranked_appearances", [])[: max(1, top_k)]
        if not selected:
            continue

        saved_crops: List[Dict[str, Any]] = []
        for rank_i, sel in enumerate(selected, start=1):
            f_idx = int(sel["frame_idx"])
            frame_bgr = f_map.get(f_idx)
            crop_file = crops_dir / f"track_{tid:05d}_rank{rank_i}_frame_{f_idx:05d}.jpg"
            if frame_bgr is not None:
                crop_img, padded_box = extract_padded_crop(frame_bgr, sel["bbox_pixel"], pad_ratio=CROP_PADDING_RATIO)
                cv2.imwrite(str(crop_file), crop_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            else:
                padded_box = sel["bbox_pixel"]

            saved_crops.append(
                {
                    "rank": rank_i,
                    "frame_idx": f_idx,
                    "sampled_idx": sel["sampled_idx"],
                    "timestamp": sel["timestamp"],
                    "optimal_score_S": sel["optimal_score_S"],
                    "area_pixels": sel["area_pixels"],
                    "sharpness_score": sel["sharpness_score"],
                    "confidence": sel["confidence"],
                    "bbox_normalized": sel["bbox_normalized"],
                    "bbox_pixel": sel["bbox_pixel"],
                    "padded_bbox_pixel": padded_box,
                    "crop_path": str(crop_file.resolve()),
                }
            )

        best_crop = saved_crops[0]
        extracted_tracks.append(
            {
                "track_id": tid,
                "branch_source": tr["branch_source"],
                "class": tr["class"],
                "yolo_code": tr["yolo_code"],
                "max_yolo_confidence": tr["max_yolo_confidence"],
                "yolo_confident": tr["yolo_confident"],
                "num_appearances": tr["num_appearances"],
                "best_frame_idx": best_crop["frame_idx"],
                "best_sampled_idx": best_crop["sampled_idx"],
                "best_timestamp": best_crop["timestamp"],
                "best_bbox_normalized": best_crop["bbox_normalized"],
                "best_sharpness_score": best_crop["sharpness_score"],
                "best_optimal_score_S": best_crop["optimal_score_S"],
                "best_crop_path": best_crop["crop_path"],
                "top_crops": saved_crops,
            }
        )

    return {
        "step_id": STEP_ID,
        "step_name": STEP_NAME,
        "step_description": STEP_DESCRIPTION,
        "video_id": vid_id,
        "video_filename": data_3_1["video_filename"],
        "video_path": data_3_1["video_path"],
        "video_metadata": data_3_1["video_metadata"],
        "top_k": top_k,
        "crops_directory": str(crops_dir.resolve()),
        "total_extracted_tracks": len(extracted_tracks),
        "extracted_tracks": extracted_tracks,
    }


def run_step_3_2(
    step_3_1_dir: Path = STEP_3_1_DIR,
    output_dir: Path = STEP_3_2_DIR,
    top_k: int = TOP_K_CROPS_PER_TRACK,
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
        p = get_substep_json_path(step_3_1_dir, vid)
        in_files = [p] if p.exists() else []
    else:
        in_files = sorted(step_3_1_dir.rglob(f"*_{step_3_1_dir.name}.json"))

    if limit is not None and limit > 0:
        in_files = in_files[:limit]
    if not in_files:
        raise FileNotFoundError(f"No Step 3.1 JSON files found in {step_3_1_dir}")

    print(f"\n[{STEP_ID}] {STEP_NAME} — {STEP_DESCRIPTION}")
    saved_files: List[Path] = []
    t0 = time.time()

    for p_in in tqdm(in_files, desc=f"[Step {STEP_ID}: Optimal Crop Extraction]"):
        with open(p_in, "r", encoding="utf-8") as f:
            d_3_1 = json.load(f)
        vid_id = d_3_1["video_id"]
        out_json = get_substep_json_path(output_dir, vid_id)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        vis_folder = out_json.parent / "visualization"

        f_cache = frames_cache_by_vid.get(vid_id) if frames_cache_by_vid else None
        if out_json.exists() and not overwrite:
            with open(out_json, "r", encoding="utf-8") as f:
                d_3_2 = json.load(f)
        else:
            d_3_2 = extract_top_crops_for_video(d_3_1, output_dir, top_k=top_k, frames_cache=f_cache)
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(d_3_2, f, indent=2, ensure_ascii=False)

        if visualize and (overwrite or not (vis_folder / "3.2_extracted_crops_gallery.jpg").exists()):
            visualize_step_3_2(d_3_2, vis_folder)

        saved_files.append(out_json)

    print(f"  -> Completed {STEP_NAME} ({len(saved_files)} video(s)) in {time.time() - t0:.2f}s")
    return saved_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Step {STEP_ID}: {STEP_NAME}")
    parser.add_argument("--step-3-1-dir", type=Path, default=STEP_3_1_DIR)
    parser.add_argument("--output-dir", type=Path, default=STEP_3_2_DIR)
    parser.add_argument("--top-k", type=int, default=TOP_K_CROPS_PER_TRACK)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_step_3_2(args.step_3_1_dir, args.output_dir, args.top_k, args.limit, args.video, args.overwrite)
