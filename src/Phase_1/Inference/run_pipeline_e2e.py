"""
RoadBuddy AI - Phase 1 Hierarchical End-to-End Inference Orchestrator (1.1 -> 5.1)
==================================================================================
Executes all 13 named, atomic Phase 1 sub-steps in logical order, saving isolated,
easy-to-read JSON + visualization outputs inside `Dataset_Inference/Phase_1/`:

  Stage 1 — Sampling & Scene Chunking:
    ├── 1.1_frame_sampling           : Uniform 12.0 FPS frame sampling
    └── 1.2_scene_chunking           : Scene window grouping (W = 4 frames)

  Stage 2 — Multi-Task Perception (3 Branches):
    ├── 2.1_traffic_sign_detection   : YOLOv26l + ByteTrack + Candidate ROI Proposer
    ├── 2.2_traffic_light_detection  : YOLOv26 + ByteTrack (sign-overlap filtered)
    ├── 2.3_lane_and_ego_offset      : CLRNet + EMA + Optical Flow Lane Tracker
    └── 2.4_road_surface_marking     : YOLOv26 Road Surface Markings (17 classes)

  Stage 3 — Optimal Frame Scoring & High-Res Crop Selection:
    ├── 3.1_optimal_frame_scoring    : S(f) = Area + LaplacianVar scoring curves
    └── 3.2_optimal_crop_extraction  : Top-K padded high-resolution crop extraction

  Stage 4 — Deep Sign Identification & Two-Stage OCR + Regex:
    ├── 4.1_dinov2_sign_verification : DINOv2 retrieval & false-positive discard
    ├── 4.2_dbnet_text_detection     : DBNet text line polygon localization
    ├── 4.3_vietocr_recognition      : VietOCR Vietnamese text recognition
    └── 4.4_regex_rule_parsing       : Regex speed/dimension/time rule extraction

  Stage 5 — Final Specification Scene Export:
    └── 5.1_final_scene_export       : Final Scene JSON + `5.1_final_dashboard.mp4`

Usage examples:
  1. Full pipeline (1.1 -> 5.1) on one video:
     python run_pipeline_e2e.py --video 0ad45230_447_clip_006_0031_0037_N.mp4 --overwrite

  2. Run a specific range of sub-steps (e.g. 2.1 -> 2.4):
     python run_pipeline_e2e.py --video 0ad45230_447_clip_006_0031_0037_N.mp4 --start-step 2.1 --end-step 2.4 --overwrite

  3. Run a single sub-step only (e.g. --only-step 2.3):
     python run_pipeline_e2e.py --video 0ad45230_447_clip_006_0031_0037_N.mp4 --only-step 2.3 --overwrite
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np

CURRENT_SRC_DIR = Path(__file__).resolve().parent
if str(CURRENT_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_SRC_DIR))

from config import (
    DEFAULT_SAMPLING_FPS,
    INPUT_VIDEOS_DIR,
    OPTIMAL_SCORE_ALPHA,
    OUTPUT_PHASE1_ROOT,
    PHASE1_SUBSTEPS_ORDER,
    SCENE_WINDOW_SIZE,
    SUBSTEP_ID_LIST,
    TOP_K_CROPS_PER_TRACK,
    ensure_output_directories,
    get_substep_json_path,
)
from step_1_1_frame_sampling import run_step_1_1
from step_1_2_scene_chunking import run_step_1_2
from step_2_1_traffic_sign_detection import run_step_2_1
from step_2_2_traffic_light_detection import run_step_2_2
from step_2_3_lane_and_ego_offset import run_step_2_3
from step_2_4_road_surface_marking import run_step_2_4
from step_3_1_optimal_frame_scoring import run_step_3_1
from step_3_2_optimal_crop_extraction import run_step_3_2
from step_4_1_dinov2_sign_verification import run_step_4_1
from step_4_2_dbnet_text_detection import run_step_4_2
from step_4_3_vietocr_recognition import run_step_4_3
from step_4_4_regex_rule_parsing import run_step_4_4
from step_5_1_final_scene_export import run_step_5_1
from visualizer import decode_specific_frames


def _normalize_step_arg(step_str: str) -> str:
    """Maps shorthand integer stages ('1'..'5') or exact sub-step IDs ('1.1'..'5.1')."""
    s = str(step_str).strip()
    if s in SUBSTEP_ID_LIST:
        return s
    stage_defaults = {"1": "1.1", "2": "2.1", "3": "3.1", "4": "4.1", "5": "5.1"}
    if s in stage_defaults:
        return stage_defaults[s]
    raise ValueError(f"Unknown step '{step_str}'. Valid sub-steps: {SUBSTEP_ID_LIST}")


def _normalize_end_step_arg(step_str: str) -> str:
    s = str(step_str).strip()
    if s in SUBSTEP_ID_LIST:
        return s
    stage_ends = {"1": "1.2", "2": "2.4", "3": "3.2", "4": "4.4", "5": "5.1"}
    if s in stage_ends:
        return stage_ends[s]
    raise ValueError(f"Unknown end-step '{step_str}'. Valid sub-steps: {SUBSTEP_ID_LIST}")


def run_end_to_end_pipeline(
    input_videos_dir: Path = INPUT_VIDEOS_DIR,
    output_root: Path = OUTPUT_PHASE1_ROOT,
    sampling_fps: float = DEFAULT_SAMPLING_FPS,
    window_size: int = SCENE_WINDOW_SIZE,
    alpha: float = OPTIMAL_SCORE_ALPHA,
    top_k: int = TOP_K_CROPS_PER_TRACK,
    limit: Optional[int] = None,
    video_name: Optional[str] = None,
    overwrite: bool = False,
    visualize: bool = True,
    start_step: str = "1.1",
    end_step: str = "5.1",
) -> None:
    ensure_output_directories(output_root)

    s_start = _normalize_step_arg(start_step)
    s_end = _normalize_end_step_arg(end_step)
    idx_start = SUBSTEP_ID_LIST.index(s_start)
    idx_end = SUBSTEP_ID_LIST.index(s_end)
    if idx_start > idx_end:
        raise ValueError(f"start_step ({s_start}) must come before or equal end_step ({s_end})")

    active_ids = set(SUBSTEP_ID_LIST[idx_start : idx_end + 1])

    dirs = {sid: output_root / fname for sid, fname, _, _ in PHASE1_SUBSTEPS_ORDER}

    print("#" * 86)
    print("🚀 ROADBUDDY AI - PHASE 1 HIERARCHICAL INFERENCE PIPELINE (SUB-STEPS 1.1 -> 5.1)")
    print("#" * 86)
    print(f"📂 Input Videos Folder : {input_videos_dir}")
    print(f"📂 Output Root Folder  : {output_root}")
    for sid, fname, _, desc in PHASE1_SUBSTEPS_ORDER:
        marker = "✅ [RUN]" if sid in active_ids else "⏭️ [SKIP]"
        print(f"   {marker} {fname:<32} — {desc}")
    print("#" * 86)

    t_total = time.time()

    # Single-video fast RAM frame cache: decode sampled frames ONCE when processing 1 video
    frames_cache_by_vid: Dict[str, Dict[int, np.ndarray]] = {}

    if "1.1" in active_ids:
        run_step_1_1(
            input_videos_dir=input_videos_dir,
            output_dir=dirs["1.1"],
            target_fps=sampling_fps,
            limit=limit,
            video_name=video_name,
            overwrite=overwrite,
            visualize=visualize,
        )

    # Pre-populate single-video RAM frame cache from 1.1 if running on 1 video (eliminates repeated MP4 decodes!)
    if video_name or limit == 1:
        s11_files = (
            [get_substep_json_path(dirs["1.1"], Path(video_name).stem)]
            if video_name
            else sorted(dirs["1.1"].rglob(f"*_{dirs['1.1'].name}.json"))[:1]
        )
        for p11 in s11_files:
            if p11.exists():
                d11 = json.load(open(p11, "r", encoding="utf-8"))
                vid_id = d11["video_id"]
                f_indices = [int(f["frame_idx"]) for f in d11.get("sampled_frames", [])]
                frames_cache_by_vid[vid_id] = decode_specific_frames(Path(d11["video_path"]), f_indices)

    if "1.2" in active_ids:
        run_step_1_2(
            step_1_1_dir=dirs["1.1"],
            output_dir=dirs["1.2"],
            window_size=window_size,
            limit=limit,
            video_name=video_name,
            overwrite=overwrite,
            visualize=visualize,
            frames_cache_by_vid=frames_cache_by_vid,
        )

    if "2.1" in active_ids:
        run_step_2_1(
            step_1_2_dir=dirs["1.2"],
            output_dir=dirs["2.1"],
            limit=limit,
            video_name=video_name,
            overwrite=overwrite,
            visualize=visualize,
            frames_cache_by_vid=frames_cache_by_vid,
        )

    if "2.2" in active_ids:
        run_step_2_2(
            step_1_2_dir=dirs["1.2"],
            step_2_1_dir=dirs["2.1"],
            output_dir=dirs["2.2"],
            limit=limit,
            video_name=video_name,
            overwrite=overwrite,
            visualize=visualize,
            frames_cache_by_vid=frames_cache_by_vid,
        )

    if "2.3" in active_ids:
        run_step_2_3(
            step_1_2_dir=dirs["1.2"],
            output_dir=dirs["2.3"],
            limit=limit,
            video_name=video_name,
            overwrite=overwrite,
            visualize=visualize,
            frames_cache_by_vid=frames_cache_by_vid,
        )

    if "2.4" in active_ids:
        run_step_2_4(
            step_1_2_dir=dirs["1.2"],
            output_dir=dirs["2.4"],
            limit=limit,
            video_name=video_name,
            overwrite=overwrite,
            visualize=visualize,
            frames_cache_by_vid=frames_cache_by_vid,
        )

    if "3.1" in active_ids:
        run_step_3_1(
            step_2_1_dir=dirs["2.1"],
            step_2_2_dir=dirs["2.2"],
            output_dir=dirs["3.1"],
            alpha=alpha,
            limit=limit,
            video_name=video_name,
            overwrite=overwrite,
            visualize=visualize,
            frames_cache_by_vid=frames_cache_by_vid,
        )

    if "3.2" in active_ids:
        run_step_3_2(
            step_3_1_dir=dirs["3.1"],
            output_dir=dirs["3.2"],
            top_k=top_k,
            limit=limit,
            video_name=video_name,
            overwrite=overwrite,
            visualize=visualize,
            frames_cache_by_vid=frames_cache_by_vid,
        )

    if "4.1" in active_ids:
        run_step_4_1(
            step_3_2_dir=dirs["3.2"],
            output_dir=dirs["4.1"],
            limit=limit,
            video_name=video_name,
            overwrite=overwrite,
            visualize=visualize,
        )

    if "4.2" in active_ids:
        run_step_4_2(
            step_4_1_dir=dirs["4.1"],
            output_dir=dirs["4.2"],
            limit=limit,
            video_name=video_name,
            overwrite=overwrite,
            visualize=visualize,
        )

    if "4.3" in active_ids:
        run_step_4_3(
            step_4_2_dir=dirs["4.2"],
            output_dir=dirs["4.3"],
            limit=limit,
            video_name=video_name,
            overwrite=overwrite,
            visualize=visualize,
        )

    if "4.4" in active_ids:
        run_step_4_4(
            step_4_3_dir=dirs["4.3"],
            output_dir=dirs["4.4"],
            limit=limit,
            video_name=video_name,
            overwrite=overwrite,
            visualize=visualize,
        )

    if "5.1" in active_ids:
        run_step_5_1(
            step_1_2_dir=dirs["1.2"],
            step_2_1_dir=dirs["2.1"],
            step_2_2_dir=dirs["2.2"],
            step_2_3_dir=dirs["2.3"],
            step_2_4_dir=dirs["2.4"],
            step_4_4_dir=dirs["4.4"],
            output_dir=dirs["5.1"],
            limit=limit,
            video_name=video_name,
            overwrite=overwrite,
            visualize=visualize,
            frames_cache_by_vid=frames_cache_by_vid,
        )

    frames_cache_by_vid.clear()
    elapsed = time.time() - t_total
    print("#" * 86)
    print(f"✅ PHASE 1 HIERARCHICAL INFERENCE ({s_start} -> {s_end}) COMPLETED IN {elapsed:.2f} SECONDS!")
    print(f"👉 Final Scene JSONs ready at: {dirs['5.1']}")
    print("#" * 86)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RoadBuddy AI - Phase 1 Hierarchical Runner (1.1 -> 5.1)")
    parser.add_argument("--input-dir", type=Path, default=INPUT_VIDEOS_DIR)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_PHASE1_ROOT)
    parser.add_argument("--fps", type=float, default=DEFAULT_SAMPLING_FPS)
    parser.add_argument("--window-size", type=int, default=SCENE_WINDOW_SIZE)
    parser.add_argument("--alpha", type=float, default=OPTIMAL_SCORE_ALPHA)
    parser.add_argument("--top-k", type=int, default=TOP_K_CROPS_PER_TRACK)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-visualize", action="store_true")
    parser.add_argument("--start-step", type=str, default="1.1", help="Start sub-step (e.g. 1.1, 2.1, 4.1)")
    parser.add_argument("--end-step", type=str, default="5.1", help="End sub-step (e.g. 2.4, 4.4, 5.1)")
    parser.add_argument("--only-step", type=str, default=None, help="Run only one specific sub-step (e.g. 2.3)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    s_start = args.only_step if args.only_step else args.start_step
    s_end = args.only_step if args.only_step else args.end_step
    run_end_to_end_pipeline(
        input_videos_dir=args.input_dir,
        output_root=args.output_root,
        sampling_fps=args.fps,
        window_size=args.window_size,
        alpha=args.alpha,
        top_k=args.top_k,
        limit=args.limit,
        video_name=args.video,
        overwrite=args.overwrite,
        visualize=not args.no_visualize,
        start_step=s_start,
        end_step=s_end,
    )
