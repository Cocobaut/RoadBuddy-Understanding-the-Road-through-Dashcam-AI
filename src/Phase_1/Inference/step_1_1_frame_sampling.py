"""
RoadBuddy AI - Phase 1 Inference: Sub-Step 1.1 (1.1_frame_sampling)
===================================================================
Extracts uniform frame sampling indices at `target_fps` (default 12.0 FPS)
from raw dashcam videos and saves isolated sampling metadata + contact sheet.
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
    DEFAULT_SAMPLING_FPS,
    INPUT_VIDEOS_DIR,
    STEP_1_1_DIR,
    ensure_output_directories,
    get_substep_json_path,
)
from visualizer import visualize_step_1_1

STEP_ID = "1.1"
STEP_NAME = "1.1_frame_sampling"
STEP_DESCRIPTION = "Lấy mẫu khung hình chuẩn hóa 12.0 FPS từ video camera hành trình gốc"


def sample_video_frames(video_path: Path, target_fps: float = DEFAULT_SAMPLING_FPS) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if native_fps <= 1e-3:
        native_fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    if total_frames <= 0:
        count = 0
        while cap.read()[0]:
            count += 1
        total_frames = count
    cap.release()

    duration_sec = round(total_frames / native_fps, 4) if total_frames > 0 else 0.0
    effective_fps = min(native_fps, max(1.0, float(target_fps)))
    step_ratio = native_fps / effective_fps

    sampled_frames: List[Dict[str, Any]] = []
    sampled_idx = 0
    cursor = 0.0
    seen_raw = set()

    while int(round(cursor)) < total_frames:
        raw_idx = int(round(cursor))
        if raw_idx not in seen_raw and raw_idx < total_frames:
            seen_raw.add(raw_idx)
            sampled_frames.append(
                {
                    "sampled_idx": sampled_idx,
                    "frame_idx": raw_idx,
                    "timestamp": round(raw_idx / native_fps, 3),
                }
            )
            sampled_idx += 1
        cursor += step_ratio

    return {
        "step_id": STEP_ID,
        "step_name": STEP_NAME,
        "step_description": STEP_DESCRIPTION,
        "video_id": video_path.stem,
        "video_filename": video_path.name,
        "video_path": str(video_path.resolve()),
        "video_metadata": {
            "native_fps": round(native_fps, 3),
            "sampling_fps": round(effective_fps, 3),
            "total_raw_frames": total_frames,
            "total_sampled_frames": len(sampled_frames),
            "width": width,
            "height": height,
            "duration_sec": duration_sec,
        },
        "sampled_frames": sampled_frames,
    }


def run_step_1_1(
    input_videos_dir: Path = INPUT_VIDEOS_DIR,
    output_dir: Path = STEP_1_1_DIR,
    target_fps: float = DEFAULT_SAMPLING_FPS,
    limit: Optional[int] = None,
    video_name: Optional[str] = None,
    overwrite: bool = False,
    visualize: bool = True,
    frames_cache_by_vid: Optional[Dict[str, Dict[int, np.ndarray]]] = None,
) -> List[Path]:
    ensure_output_directories(output_dir.parent)
    output_dir.mkdir(parents=True, exist_ok=True)

    valid_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    if video_name:
        cand = input_videos_dir / video_name
        if not cand.exists() and not video_name.endswith(".mp4"):
            cand = input_videos_dir / f"{video_name}.mp4"
        video_files = [cand] if cand.exists() else []
    else:
        video_files = sorted([p for p in input_videos_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_exts])

    if limit is not None and limit > 0:
        video_files = video_files[:limit]
    if not video_files:
        raise FileNotFoundError(f"No video files found in {input_videos_dir}")

    print(f"\n[{STEP_ID}] {STEP_NAME} — {STEP_DESCRIPTION}")
    saved_files: List[Path] = []
    t0 = time.time()

    for vpath in tqdm(video_files, desc=f"[Step {STEP_ID}: Frame Sampling]"):
        vid_id = vpath.stem
        out_json = get_substep_json_path(output_dir, vid_id)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        vis_folder = out_json.parent / "visualization"

        if out_json.exists() and not overwrite:
            with open(out_json, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = sample_video_frames(vpath, target_fps=target_fps)
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

        if visualize and (overwrite or not (vis_folder / "1.1_frame_sampling_contact_sheet.jpg").exists()):
            f_cache = frames_cache_by_vid.get(vid_id) if frames_cache_by_vid else None
            visualize_step_1_1(data, vis_folder, frames_cache=f_cache)

        saved_files.append(out_json)

    print(f"  -> Completed {STEP_NAME} ({len(saved_files)} video(s)) in {time.time() - t0:.2f}s")
    return saved_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Step {STEP_ID}: {STEP_NAME}")
    parser.add_argument("--input-dir", type=Path, default=INPUT_VIDEOS_DIR)
    parser.add_argument("--output-dir", type=Path, default=STEP_1_1_DIR)
    parser.add_argument("--fps", type=float, default=DEFAULT_SAMPLING_FPS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_step_1_1(args.input_dir, args.output_dir, args.fps, args.limit, args.video, args.overwrite)
