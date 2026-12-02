"""
RoadBuddy AI - Phase 1 Inference: Sub-Step 4.4 (4.4_regex_rule_parsing)
=======================================================================
OCR Stage 3 (Specification Section 1.3.3): Parses recognized OCR strings from
Sub-Step 4.3 via Regex to extract structured traffic rules (`speed_limit`,
`min_speed_limit`, `dimension_limit`, `time_restriction`) and finalizes attributes.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from config import (
    STEP_4_3_DIR,
    STEP_4_4_DIR,
    ensure_output_directories,
    get_substep_json_path,
)
from models import parse_ocr_regex_attributes
from visualizer import visualize_step_4_4

STEP_ID = "4.4"
STEP_NAME = "4.4_regex_rule_parsing"
STEP_DESCRIPTION = "OCR Giai đoạn 3: Hậu xử lý Regex trích xuất tham số luật (tốc độ, tải trọng/chiều cao, khung giờ cấm)"


def parse_rules_for_video(data_4_3: Dict[str, Any]) -> Dict[str, Any]:
    identified_tracks: List[Dict[str, Any]] = []
    for tr in data_4_3.get("tracks_with_ocr", []):
        ocr_text = tr.get("ocr_text", "")
        rules = parse_ocr_regex_attributes(ocr_text) if tr["branch_source"] == "traffic_sign" else []
        dino_matches = tr.get("dinov2_top_matches", [])

        attrs: Dict[str, Any] = {
            "code": tr["final_code"],
            "yolo_code": tr["yolo_code"],
            "max_yolo_confidence": tr.get("max_yolo_confidence", 0.0),
            "identification_source": tr.get("identification_source", "yolov26l"),
            "sharpness_score": tr["best_sharpness_score"],
            "optimal_score_S": tr["best_optimal_score_S"],
        }
        if dino_matches:
            attrs["dinov2_top1_code"] = dino_matches[0]["code"]
            attrs["dinov2_similarity"] = dino_matches[0]["similarity"]
            attrs["dinov2_category"] = dino_matches[0].get("category", "")
        if rules:
            attrs["parsed_rules"] = rules

        identified_tracks.append(
            {
                "track_id": tr["track_id"],
                "branch_source": tr["branch_source"],
                "class": tr["class"],
                "best_frame_idx": tr["best_frame_idx"],
                "best_sampled_idx": tr["best_sampled_idx"],
                "best_timestamp": tr["best_timestamp"],
                "bbox_normalized": tr["best_bbox_normalized"],
                "best_crop_path": tr["best_crop_path"],
                "ocr_text": ocr_text,
                "ocr_detected_lines": tr.get("ocr_detected_lines", []),
                "attributes": attrs,
                "dinov2_top_matches": dino_matches,
            }
        )

    return {
        "step_id": STEP_ID,
        "step_name": STEP_NAME,
        "step_description": STEP_DESCRIPTION,
        "video_id": data_4_3["video_id"],
        "video_filename": data_4_3["video_filename"],
        "video_path": data_4_3["video_path"],
        "video_metadata": data_4_3["video_metadata"],
        "total_identified_tracks": len(identified_tracks),
        "identified_tracks": identified_tracks,
    }


def run_step_4_4(
    step_4_3_dir: Path = STEP_4_3_DIR,
    output_dir: Path = STEP_4_4_DIR,
    limit: Optional[int] = None,
    video_name: Optional[str] = None,
    overwrite: bool = False,
    visualize: bool = True,
) -> List[Path]:
    ensure_output_directories(output_dir.parent)
    output_dir.mkdir(parents=True, exist_ok=True)

    if video_name:
        vid = Path(video_name).stem
        p = get_substep_json_path(step_4_3_dir, vid)
        in_files = [p] if p.exists() else []
    else:
        in_files = sorted(step_4_3_dir.rglob(f"*_{step_4_3_dir.name}.json"))

    if limit is not None and limit > 0:
        in_files = in_files[:limit]
    if not in_files:
        raise FileNotFoundError(f"No Step 4.3 JSON files found in {step_4_3_dir}")

    print(f"\n[{STEP_ID}] {STEP_NAME} — {STEP_DESCRIPTION}")
    saved_files: List[Path] = []
    t0 = time.time()

    for p_in in tqdm(in_files, desc=f"[Step {STEP_ID}: Regex Rule Parsing]"):
        with open(p_in, "r", encoding="utf-8") as f:
            d_4_3 = json.load(f)
        vid_id = d_4_3["video_id"]
        out_json = get_substep_json_path(output_dir, vid_id)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        vis_folder = out_json.parent / "visualization"

        if out_json.exists() and not overwrite:
            with open(out_json, "r", encoding="utf-8") as f:
                d_4_4 = json.load(f)
        else:
            d_4_4 = parse_rules_for_video(d_4_3)
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(d_4_4, f, indent=2, ensure_ascii=False)

        if visualize and (overwrite or not (vis_folder / "4.4_regex_rule_parsing_summary.jpg").exists()):
            visualize_step_4_4(d_4_4, vis_folder)

        saved_files.append(out_json)

    print(f"  -> Completed {STEP_NAME} ({len(saved_files)} video(s)) in {time.time() - t0:.2f}s")
    return saved_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Step {STEP_ID}: {STEP_NAME}")
    parser.add_argument("--step-4-3-dir", type=Path, default=STEP_4_3_DIR)
    parser.add_argument("--output-dir", type=Path, default=STEP_4_4_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_step_4_4(args.step_4_3_dir, args.output_dir, args.limit, args.video, args.overwrite)
