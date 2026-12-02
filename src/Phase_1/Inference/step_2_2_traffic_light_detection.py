"""
RoadBuddy AI - Phase 1 Inference: Sub-Step 2.2 (2.2_traffic_light_detection)
============================================================================
Branch 1B: Runs YOLOv26 Traffic Light Detection + ByteTrack across sampled frames,
cross-filtering overlapping traffic sign boxes from Sub-Step 2.1.
Outputs ONLY traffic light tracks & detections.
"""

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO

from config import (
    CHECKPOINT_TRAFFIC_LIGHT,
    LIGHT_TRACK_ID_OFFSET,
    STEP_1_2_DIR,
    STEP_2_1_DIR,
    STEP_2_2_DIR,
    TRACKER_CONFIG,
    YOLO_IMGSZ,
    YOLO_IOU_THRESH,
    YOLO_LIGHT_CONF,
    ensure_output_directories,
    get_substep_json_path,
)
from step_2_1_traffic_sign_detection import compute_iou_px
from visualizer import decode_specific_frames, visualize_step_2_2

STEP_ID = "2.2"
STEP_NAME = "2.2_traffic_light_detection"
STEP_DESCRIPTION = "Nhánh 1B: Nhận diện & theo vết đèn tín hiệu giao thông bằng YOLOv26 + ByteTrack"


def infer_traffic_lights_for_video(
    light_model: YOLO,
    data_1_2: Dict[str, Any],
    sign_boxes_by_frame: Dict[int, List[List[int]]],
    device: torch.device,
    use_fp16: bool,
    frames_cache: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[str, Any]:
    if hasattr(light_model, "predictor") and light_model.predictor is not None:
        light_model.predictor = None

    video_path = Path(data_1_2["video_path"])
    sampled_frames = data_1_2["sampled_frames"]
    f_map = decode_specific_frames(video_path, [int(f["frame_idx"]) for f in sampled_frames], frames_cache)

    frame_records: List[Dict[str, Any]] = []
    tracks_summary: Dict[int, Dict[str, Any]] = {}

    for s_info in sampled_frames:
        raw_idx = int(s_info["frame_idx"])
        frame_bgr = f_map.get(raw_idx)
        if frame_bgr is None:
            continue

        light_results = light_model.track(
            source=frame_bgr,
            persist=True,
            tracker=TRACKER_CONFIG,
            conf=YOLO_LIGHT_CONF,
            iou=YOLO_IOU_THRESH,
            imgsz=YOLO_IMGSZ,
            half=use_fp16,
            device=device,
            verbose=False,
        )

        dets_in_frame: List[Dict[str, Any]] = []
        sign_boxes = sign_boxes_by_frame.get(raw_idx, [])

        if light_results and len(light_results[0].boxes) > 0:
            boxes = light_results[0].boxes
            xyxyn_list = boxes.xyxyn.cpu().numpy()
            xyxy_list = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

            if ids is not None:
                for i in range(len(confs)):
                    bbox_px = [int(round(float(v))) for v in xyxy_list[i]]
                    l_area = max(1, (bbox_px[2] - bbox_px[0]) * (bbox_px[3] - bbox_px[1]))
                    overlaps_sign = False
                    for sb in sign_boxes:
                        ix1, iy1 = max(bbox_px[0], sb[0]), max(bbox_px[1], sb[1])
                        ix2, iy2 = min(bbox_px[2], sb[2]), min(bbox_px[3], sb[3])
                        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                        s_area = max(1, (sb[2] - sb[0]) * (sb[3] - sb[1]))
                        if inter > 0 and (
                            inter / float(l_area) >= 0.25
                            or inter / float(s_area) >= 0.25
                            or compute_iou_px(bbox_px, sb) >= 0.15
                        ):
                            overlaps_sign = True
                            break
                    if overlaps_sign:
                        continue

                    tid = LIGHT_TRACK_ID_OFFSET + int(ids[i])
                    cls_id = int(clss[i])
                    light_color = light_model.names.get(cls_id, f"light_{cls_id}")
                    bbox_norm = [round(float(v), 4) for v in xyxyn_list[i]]
                    conf_val = round(float(confs[i]), 4)

                    det_entry = {
                        "track_id": tid,
                        "branch_source": "traffic_light",
                        "class": f"traffic_light_{light_color}",
                        "yolo_code": f"LIGHT_{light_color.upper()}",
                        "confidence": conf_val,
                        "yolo_confident": True,
                        "frame_idx": raw_idx,
                        "sampled_idx": s_info["sampled_idx"],
                        "timestamp": s_info["timestamp"],
                        "bbox_normalized": bbox_norm,
                        "bbox_pixel": bbox_px,
                    }
                    dets_in_frame.append(det_entry)
                    tracks_summary.setdefault(
                        tid,
                        {
                            "track_id": tid,
                            "branch_source": "traffic_light",
                            "class": f"traffic_light_{light_color}",
                            "yolo_code": f"LIGHT_{light_color.upper()}",
                            "yolo_confident": True,
                            "appearances": [],
                        },
                    )["appearances"].append(det_entry)

        frame_records.append(
            {
                "frame_idx": raw_idx,
                "sampled_idx": s_info["sampled_idx"],
                "timestamp": s_info["timestamp"],
                "light_detections": dets_in_frame,
            }
        )

    valid_tracks: Dict[int, Dict[str, Any]] = {}
    dropped_tids = set()
    for tid, tr in tracks_summary.items():
        if len(tr["appearances"]) < 2:
            dropped_tids.add(tid)
            continue
        tr["max_confidence"] = round(max((float(a["confidence"]) for a in tr["appearances"]), default=0.0), 4)
        valid_tracks[tid] = tr

    if dropped_tids:
        for fr in frame_records:
            fr["light_detections"] = [d for d in fr["light_detections"] if int(d["track_id"]) not in dropped_tids]

    return {
        "step_id": STEP_ID,
        "step_name": STEP_NAME,
        "step_description": STEP_DESCRIPTION,
        "video_id": data_1_2["video_id"],
        "video_filename": data_1_2["video_filename"],
        "video_path": data_1_2["video_path"],
        "video_metadata": data_1_2["video_metadata"],
        "total_light_tracks": len(valid_tracks),
        "light_tracks_summary": list(valid_tracks.values()),
        "frame_detections": frame_records,
    }


def run_step_2_2(
    step_1_2_dir: Path = STEP_1_2_DIR,
    step_2_1_dir: Path = STEP_2_1_DIR,
    output_dir: Path = STEP_2_2_DIR,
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
        p = get_substep_json_path(step_1_2_dir, vid)
        in_files = [p] if p.exists() else []
    else:
        in_files = sorted(step_1_2_dir.rglob(f"*_{step_1_2_dir.name}.json"))

    if limit is not None and limit > 0:
        in_files = in_files[:limit]
    if not in_files:
        raise FileNotFoundError(f"No Step 1.2 JSON files found in {step_1_2_dir}")

    print(f"\n[{STEP_ID}] {STEP_NAME} — {STEP_DESCRIPTION}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"
    light_model = None
    saved_files: List[Path] = []
    t0 = time.time()

    try:
        for p_in in tqdm(in_files, desc=f"[Step {STEP_ID}: YOLOv26 Traffic Lights]"):
            with open(p_in, "r", encoding="utf-8") as f:
                d_1_2 = json.load(f)
            vid_id = d_1_2["video_id"]
            out_json = get_substep_json_path(output_dir, vid_id)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            vis_folder = out_json.parent / "visualization"

            f_cache = frames_cache_by_vid.get(vid_id) if frames_cache_by_vid else None
            if out_json.exists() and not overwrite:
                with open(out_json, "r", encoding="utf-8") as f:
                    d_2_2 = json.load(f)
            else:
                if light_model is None:
                    light_model = YOLO(str(CHECKPOINT_TRAFFIC_LIGHT))
                sign_boxes_by_frame: Dict[int, List[List[int]]] = {}
                p_2_1 = get_substep_json_path(step_2_1_dir, vid_id)
                if p_2_1.exists():
                    with open(p_2_1, "r", encoding="utf-8") as f:
                        d_2_1 = json.load(f)
                    for fr in d_2_1.get("frame_detections", []):
                        sign_boxes_by_frame[int(fr["frame_idx"])] = [
                            s["bbox_pixel"] for s in fr.get("sign_detections", []) if s.get("yolo_code") != "CANDIDATE_SIGN"
                        ]
                d_2_2 = infer_traffic_lights_for_video(light_model, d_1_2, sign_boxes_by_frame, device, use_fp16, frames_cache=f_cache)
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump(d_2_2, f, indent=2, ensure_ascii=False)

            if visualize and (overwrite or not (vis_folder / "2.2_traffic_light_preview.mp4").exists()):
                visualize_step_2_2(d_2_2, vis_folder, frames_cache=f_cache)

            saved_files.append(out_json)
    finally:
        if light_model is not None:
            del light_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"  -> Completed {STEP_NAME} ({len(saved_files)} video(s)) in {time.time() - t0:.2f}s")
    return saved_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Step {STEP_ID}: {STEP_NAME}")
    parser.add_argument("--step-1-2-dir", type=Path, default=STEP_1_2_DIR)
    parser.add_argument("--step-2-1-dir", type=Path, default=STEP_2_1_DIR)
    parser.add_argument("--output-dir", type=Path, default=STEP_2_2_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_step_2_2(args.step_1_2_dir, args.step_2_1_dir, args.output_dir, args.limit, args.video, args.overwrite)
