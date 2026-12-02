"""
RoadBuddy AI - Phase 1 Inference: Sub-Step 1.2 (1.2_scene_chunking)
===================================================================
Groups consecutive sampled frames from Sub-Step 1.1 into non-overlapping
Scene windows of size W = 4 frames (`scene_id`, `timestamp_range`, `frame_indices`).
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from tqdm import tqdm

from config import (
    SCENE_WINDOW_SIZE,
    STEP_1_1_DIR,
    STEP_1_2_DIR,
    ensure_output_directories,
    get_substep_json_path,
)
from visualizer import visualize_step_1_2

STEP_ID = "1.2"
STEP_NAME = "1.2_scene_chunking"
STEP_DESCRIPTION = "Gom nhóm cửa sổ ngữ cảnh thời gian Scene (W = 4 khung hình liên tiếp)"


def chunk_frames_into_scenes(data_1_1: Dict[str, Any], window_size: int = SCENE_WINDOW_SIZE) -> Dict[str, Any]:
    sampled_frames = data_1_1.get("sampled_frames", [])
    meta_in = dict(data_1_1.get("video_metadata", {}))
    effective_fps = float(meta_in.get("sampling_fps", 12.0))
    duration_sec = float(meta_in.get("duration_sec", 0.0))

    scenes: List[Dict[str, Any]] = []
    for scene_id, start_i in enumerate(range(0, len(sampled_frames), window_size)):
        chunk = sampled_frames[start_i : start_i + window_size]
        if not chunk:
            continue
        t_start = chunk[0]["timestamp"]
        t_end = round(min(duration_sec, chunk[-1]["timestamp"] + (1.0 / max(1.0, effective_fps))), 3)
        scenes.append(
            {
                "scene_id": scene_id,
                "timestamp_range": [t_start, t_end],
                "frame_indices": [item["frame_idx"] for item in chunk],
                "sampled_indices": [item["sampled_idx"] for item in chunk],
            }
        )

    meta_in["window_size"] = window_size
    meta_in["total_scenes"] = len(scenes)

    return {
        "step_id": STEP_ID,
        "step_name": STEP_NAME,
        "step_description": STEP_DESCRIPTION,
        "video_id": data_1_1["video_id"],
        "video_filename": data_1_1["video_filename"],
        "video_path": data_1_1["video_path"],
        "video_metadata": meta_in,
        "sampled_frames": sampled_frames,
        "scenes": scenes,
    }


def run_step_1_2(
    step_1_1_dir: Path = STEP_1_1_DIR,
    output_dir: Path = STEP_1_2_DIR,
    window_size: int = SCENE_WINDOW_SIZE,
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
        p = get_substep_json_path(step_1_1_dir, vid)
        in_files = [p] if p.exists() else []
    else:
        in_files = sorted(step_1_1_dir.rglob(f"*_{step_1_1_dir.name}.json"))

    if limit is not None and limit > 0:
        in_files = in_files[:limit]
    if not in_files:
        raise FileNotFoundError(f"No Step 1.1 JSON files found in {step_1_1_dir}")

    print(f"\n[{STEP_ID}] {STEP_NAME} — {STEP_DESCRIPTION}")
    saved_files: List[Path] = []
    t0 = time.time()

    for p_in in tqdm(in_files, desc=f"[Step {STEP_ID}: Scene Chunking]"):
        with open(p_in, "r", encoding="utf-8") as f:
            d_1_1 = json.load(f)
        vid_id = d_1_1["video_id"]
        out_json = get_substep_json_path(output_dir, vid_id)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        vis_folder = out_json.parent / "visualization"

        if out_json.exists() and not overwrite:
            with open(out_json, "r", encoding="utf-8") as f:
                d_1_2 = json.load(f)
        else:
            d_1_2 = chunk_frames_into_scenes(d_1_1, window_size=window_size)
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(d_1_2, f, indent=2, ensure_ascii=False)

        if visualize and (overwrite or not (vis_folder / "1.2_scene_chunking_overview.jpg").exists()):
            f_cache = frames_cache_by_vid.get(vid_id) if frames_cache_by_vid else None
            visualize_step_1_2(d_1_2, vis_folder, frames_cache=f_cache)

        saved_files.append(out_json)

    print(f"  -> Completed {STEP_NAME} ({len(saved_files)} video(s)) in {time.time() - t0:.2f}s")
    return saved_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Step {STEP_ID}: {STEP_NAME}")
    parser.add_argument("--step-1-1-dir", type=Path, default=STEP_1_1_DIR)
    parser.add_argument("--output-dir", type=Path, default=STEP_1_2_DIR)
    parser.add_argument("--window-size", type=int, default=SCENE_WINDOW_SIZE)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_step_1_2(args.step_1_1_dir, args.output_dir, args.window_size, args.limit, args.video, args.overwrite)
