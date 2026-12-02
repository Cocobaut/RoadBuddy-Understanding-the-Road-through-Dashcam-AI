"""
RoadBuddy AI - Phase 1 Inference: Sub-Step 5.1 (5.1_final_scene_export)
=======================================================================
Aggregates all clean sub-step outputs:
  - `1.2_scene_chunking`         -> Scene windows (`scene_id`, `timestamp_range`, `frame_indices`)
  - `2.1_traffic_sign_detection` + `2.2_traffic_light_detection` -> Per-frame bboxes
  - `2.3_lane_and_ego_offset`    -> Scene `ego_position` & 72-point CLRNet lane curves
  - `2.4_road_surface_marking`   -> Scene `road_markings`
  - `4.4_regex_rule_parsing`     -> Verified `tracked_objects` (DINOv2 + VietOCR + Regex)
into the final Specification Scene JSON (`<video_id>.json`) + `phase1_master_index.json`
+ composite dashboard video (`5.1_final_dashboard.mp4`).
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from config import (
    STEP_1_2_DIR,
    STEP_2_1_DIR,
    STEP_2_2_DIR,
    STEP_2_3_DIR,
    STEP_2_4_DIR,
    STEP_4_4_DIR,
    STEP_5_1_DIR,
    ensure_output_directories,
    get_substep_json_path,
)
from visualizer import visualize_step_5_1

STEP_ID = "5.1"
STEP_NAME = "5.1_final_scene_export"
STEP_DESCRIPTION = "Tổng hợp đa tác vụ theo từng Scene & Xuất JSON chuẩn Specification.pdf cho Phase 2–5"


def build_final_scene_json_and_geometry(
    d_1_2: Dict[str, Any],
    d_2_1: Dict[str, Any],
    d_2_2: Optional[Dict[str, Any]],
    d_2_3: Optional[Dict[str, Any]],
    d_2_4: Optional[Dict[str, Any]],
    d_4_4: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[int, Dict[str, Any]]]:
    identified_map: Dict[int, Dict[str, Any]] = {
        int(t["track_id"]): t for t in d_4_4.get("identified_tracks", [])
    }

    frame_boxes_by_idx: Dict[int, List[Dict[str, Any]]] = {}
    for fr in d_2_1.get("frame_detections", []):
        frame_boxes_by_idx.setdefault(int(fr["frame_idx"]), []).extend(fr.get("sign_detections", []))
    if d_2_2:
        for fr in d_2_2.get("frame_detections", []):
            frame_boxes_by_idx.setdefault(int(fr["frame_idx"]), []).extend(fr.get("light_detections", []))

    ego_by_scene: Dict[int, Dict[str, Any]] = {}
    lanes_by_frame: Dict[int, Dict[str, Any]] = {}
    if d_2_3:
        for s_ego in d_2_3.get("scene_ego_positions", []):
            ego_by_scene[int(s_ego["scene_id"])] = s_ego["ego_position"]
        for fl in d_2_3.get("frame_lanes", []):
            lanes_by_frame[int(fl["frame_idx"])] = fl["ego_position"].get("detected_lanes", {})

    rm_by_scene: Dict[int, List[Dict[str, Any]]] = {}
    rm_by_frame: Dict[int, List[Dict[str, Any]]] = {}
    if d_2_4:
        for s_rm in d_2_4.get("scene_road_markings", []):
            rm_by_scene[int(s_rm["scene_id"])] = s_rm["road_markings"]
        for frm in d_2_4.get("frame_road_markings", []):
            rm_by_frame[int(frm["frame_idx"])] = frm["road_markings"]

    frame_geometry_map: Dict[int, Dict[str, Any]] = {}
    for s_info in d_1_2.get("sampled_frames", []):
        fi = int(s_info["frame_idx"])
        frame_geometry_map[fi] = {
            "detected_lanes": lanes_by_frame.get(fi, {}),
            "road_markings": rm_by_frame.get(fi, []),
            "frame_boxes": frame_boxes_by_idx.get(fi, []),
        }

    final_scenes: List[Dict[str, Any]] = []
    for scene in d_1_2.get("scenes", []):
        sid = int(scene["scene_id"])
        f_indices = scene["frame_indices"]

        latest_bbox_by_tid: Dict[int, List[float]] = {}
        for fi in f_indices:
            for det in frame_boxes_by_idx.get(int(fi), []):
                latest_bbox_by_tid[int(det["track_id"])] = det["bbox_normalized"]

        scene_tracked_objects: List[Dict[str, Any]] = []
        for tid, scene_bbox in latest_bbox_by_tid.items():
            ident = identified_map.get(tid)
            if ident is None:
                continue
            attrs: Dict[str, Any] = {
                "code": ident["attributes"]["code"],
                "sharpness_score": ident["attributes"]["sharpness_score"],
            }
            if "dinov2_similarity" in ident["attributes"]:
                attrs["dinov2_similarity"] = ident["attributes"]["dinov2_similarity"]
            if "parsed_rules" in ident["attributes"]:
                attrs["parsed_rules"] = ident["attributes"]["parsed_rules"]

            scene_tracked_objects.append(
                {
                    "track_id": tid,
                    "class": ident["class"],
                    "best_frame_idx": ident["best_frame_idx"],
                    "bbox_normalized": scene_bbox,
                    "ocr_text": ident["ocr_text"],
                    "attributes": attrs,
                }
            )

        final_scenes.append(
            {
                "scene_id": sid,
                "timestamp_range": scene["timestamp_range"],
                "frame_indices": f_indices,
                "ego_position": ego_by_scene.get(sid, {"offset_pixels": 0.0, "lane_status": "unknown"}),
                "tracked_objects": scene_tracked_objects,
                "road_markings": rm_by_scene.get(sid, []),
            }
        )

    final_json = {
        "step_id": STEP_ID,
        "step_name": STEP_NAME,
        "step_description": STEP_DESCRIPTION,
        "video_id": d_1_2["video_id"],
        "video_filename": d_1_2["video_filename"],
        "video_path": d_1_2["video_path"],
        "video_metadata": d_1_2["video_metadata"],
        "scenes": final_scenes,
    }
    return final_json, frame_geometry_map


def run_step_5_1(
    step_1_2_dir: Path = STEP_1_2_DIR,
    step_2_1_dir: Path = STEP_2_1_DIR,
    step_2_2_dir: Path = STEP_2_2_DIR,
    step_2_3_dir: Path = STEP_2_3_DIR,
    step_2_4_dir: Path = STEP_2_4_DIR,
    step_4_4_dir: Path = STEP_4_4_DIR,
    output_dir: Path = STEP_5_1_DIR,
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
        p = get_substep_json_path(step_4_4_dir, vid)
        in_files = [p] if p.exists() else []
    else:
        in_files = sorted(step_4_4_dir.rglob(f"*_{step_4_4_dir.name}.json"))

    if limit is not None and limit > 0:
        in_files = in_files[:limit]
    if not in_files:
        raise FileNotFoundError(f"No Step 4.4 JSON files found in {step_4_4_dir}")

    print(f"\n[{STEP_ID}] {STEP_NAME} — {STEP_DESCRIPTION}")
    saved_files: List[Path] = []
    summary_records: List[Dict[str, Any]] = []
    t0 = time.time()

    for p_4_4 in tqdm(in_files, desc=f"[Step {STEP_ID}: Final Scene Export]"):
        with open(p_4_4, "r", encoding="utf-8") as f:
            d_4_4 = json.load(f)
        vid_id = d_4_4["video_id"]

        d_1_2 = json.load(open(get_substep_json_path(step_1_2_dir, vid_id), "r", encoding="utf-8"))
        d_2_1 = json.load(open(get_substep_json_path(step_2_1_dir, vid_id), "r", encoding="utf-8"))
        p_2_2 = get_substep_json_path(step_2_2_dir, vid_id)
        p_2_3 = get_substep_json_path(step_2_3_dir, vid_id)
        p_2_4 = get_substep_json_path(step_2_4_dir, vid_id)
        d_2_2 = json.load(open(p_2_2, "r", encoding="utf-8")) if p_2_2.exists() else None
        d_2_3 = json.load(open(p_2_3, "r", encoding="utf-8")) if p_2_3.exists() else None
        d_2_4 = json.load(open(p_2_4, "r", encoding="utf-8")) if p_2_4.exists() else None

        vid_folder = output_dir / vid_id
        vid_folder.mkdir(parents=True, exist_ok=True)
        vis_folder = vid_folder / "visualization"
        out_spec_json = vid_folder / f"{vid_id}.json"

        final_json, geom_map = build_final_scene_json_and_geometry(d_1_2, d_2_1, d_2_2, d_2_3, d_2_4, d_4_4)

        if overwrite or not out_spec_json.exists():
            with open(out_spec_json, "w", encoding="utf-8") as f:
                json.dump(final_json, f, indent=2, ensure_ascii=False)

        if visualize and (overwrite or not (vis_folder / "5.1_final_dashboard.mp4").exists()):
            f_cache = frames_cache_by_vid.get(vid_id) if frames_cache_by_vid else None
            visualize_step_5_1(final_json, vis_folder, frame_geometry_map=geom_map, frames_cache=f_cache)

        saved_files.append(out_spec_json)
        active_scenes = sum(1 for sc in final_json["scenes"] if sc["tracked_objects"] or sc["road_markings"])
        summary_records.append(
            {
                "video_id": vid_id,
                "final_spec_json": str(out_spec_json.resolve()),
                "visualization_folder": str(vis_folder.resolve()),
                "total_scenes": len(final_json["scenes"]),
                "active_event_scenes": active_scenes,
            }
        )

    # Upsert / merge into the shared master index so running `--video X` appends/updates
    # without wiping out previously processed videos in `Step_5/`.
    master_index = output_dir / "phase1_master_index.json"
    merged_by_vid: Dict[str, Dict[str, Any]] = {}
    if master_index.exists():
        try:
            with open(master_index, "r", encoding="utf-8") as f:
                old_index = json.load(f)
            for item in old_index.get("videos", []):
                vid_k = item.get("video_id")
                spec_p = item.get("final_spec_json")
                if vid_k and spec_p and Path(spec_p).exists():
                    merged_by_vid[vid_k] = item
        except Exception:
            pass

    for rec in summary_records:
        merged_by_vid[rec["video_id"]] = rec

    merged_videos = [merged_by_vid[k] for k in sorted(merged_by_vid.keys())]

    with open(master_index, "w", encoding="utf-8") as f:
        json.dump(
            {
                "phase": 1,
                "step_id": STEP_ID,
                "step_name": STEP_NAME,
                "description": STEP_DESCRIPTION,
                "total_videos": len(merged_videos),
                "last_run_elapsed_sec": round(time.time() - t0, 2),
                "videos": merged_videos,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"  -> Completed {STEP_NAME} ({len(saved_files)} video(s)) in {time.time() - t0:.2f}s")
    return saved_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Step {STEP_ID}: {STEP_NAME}")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_step_5_1(limit=args.limit, video_name=args.video, overwrite=args.overwrite)
