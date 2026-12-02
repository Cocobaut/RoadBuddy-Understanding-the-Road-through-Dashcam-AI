"""
RoadBuddy AI - Phase 1 Sub-Step Visualization Engine (1.1 -> 5.1)
=================================================================
Generates dedicated, isolated, self-labeled visual inspection artifacts inside
`<substep_folder>/<video_id>/visualization/` for each of the 13 sub-steps:

  - 1.1_frame_sampling           : Contact sheet of sampled 12 FPS frames.
  - 1.2_scene_chunking           : 2x2 Scene window grids (W=4) + master overview.
  - 2.1_traffic_sign_detection   : ONLY YOLOv26l traffic sign tracks + MP4 preview.
  - 2.2_traffic_light_detection  : ONLY YOLOv26 traffic light tracks + MP4 preview.
  - 2.3_lane_and_ego_offset      : ONLY CLRNet 4-lane curves (notebook 2x2 grid + MP4).
  - 2.4_road_surface_marking     : ONLY Ultralytics road surface markings (notebook 2x2 grid + MP4).
  - 3.1_optimal_frame_scoring    : S(f) = Area + LaplacianVar bar chart curves per track.
  - 3.2_optimal_crop_extraction  : High-res Top-K sharpest crops gallery per track.
  - 4.1_dinov2_sign_verification : DINOv2 Top-3 retrieval + Verified vs. Discarded audit sheet.
  - 4.2_dbnet_text_detection     : Sign crops with ONLY DBNet green text-line bounding boxes.
  - 4.3_vietocr_recognition      : Cropped text lines + VietOCR recognized Vietnamese text.
  - 4.4_regex_rule_parsing       : Final sign code + OCR + structured Regex legal rules card.
  - 5.1_final_scene_export       : Full fused Scene dashboards + `5.1_final_dashboard.mp4`.
"""

import shutil
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def _ascii_safe(text: Any) -> str:
    """Converts Vietnamese Unicode diacritics to clean ASCII for OpenCV Hershey fonts (JSONs stay UTF-8)."""
    s = str(text or "").replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")

try:
    from ultralytics.utils.plotting import Annotator, colors as ultra_colors
    HAS_ULTRA_ANNOTATOR = True
except Exception:
    HAS_ULTRA_ANNOTATOR = False


def reset_vis_dir(vis_dir: Path) -> None:
    """Clears stale visualization files before writing fresh ones."""
    if vis_dir.exists():
        shutil.rmtree(vis_dir)
    vis_dir.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# SHARED COLOR PALETTE & DRAWING HELPERS (BGR FORMAT)
# ==============================================================================
COLOR_SIGN = (0, 140, 255)         # Orange-Gold for Confident YOLOv26l Signs
COLOR_CANDIDATE = (0, 215, 255)    # Amber-Yellow for Uncertain Candidates -> DINOv2
COLOR_LIGHT = (0, 255, 255)        # Cyan-Yellow for Traffic Lights
COLOR_HUD_BG = (24, 24, 28)
COLOR_TEXT_WHITE = (245, 245, 245)
COLOR_TEXT_GREEN = (80, 255, 120)
COLOR_TEXT_WARN = (60, 180, 255)
COLOR_TEXT_RED = (90, 90, 255)

LANE_COLOR_MAP_BGR = {
    "left_outer": (0, 0, 255),      # Red
    "left_inner": (0, 255, 0),      # Green
    "right_inner": (0, 165, 255),   # Orange
    "right_outer": (255, 0, 255),   # Magenta
}

ROAD_SURFACE_CODE_TO_ID = {
    "BL": 0, "CL": 1, "DM": 2, "FB": 3, "JB": 4, "LA": 5,
    "PC": 6, "RA": 7, "SA": 8, "SL": 9, "SLA": 10, "SPL": 11,
    "SRA": 12, "WDL": 13, "WSL": 14, "YDL": 15, "YSL": 16,
    "BUS": 17, "DML": 18,
}

ROAD_TYPE_TO_CODE = {
    "arrow_left_only": "LA",
    "arrow_right_only": "RA",
    "arrow_straight_only": "SA",
    "arrow_straight_or_left": "SLA",
    "arrow_straight_or_right": "SRA",
    "stop_line": "SL",
    "pedestrian_crossing": "PC",
    "diamond_warning_marking": "DM",
    "yellow_box_junction": "JB",
    "center_line": "CL",
    "border_edge_line": "BL",
    "fishbone_speed_reduction_marking": "FB",
    "white_dashed_lane_line": "WDL",
    "white_solid_lane_line": "WSL",
    "yellow_dashed_center_line": "YDL",
    "yellow_solid_center_line": "YSL",
    "special_channelizing_line": "SPL",
    "bus_lane_marking": "BUS",
    "vehicle_distance_marking": "DML",
}


def decode_specific_frames(
    video_path: Path,
    frame_indices: List[int],
    frames_cache: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[int, np.ndarray]:
    """Returns requested raw frames from cache if available, otherwise decodes sequentially."""
    targets = set(int(i) for i in frame_indices)
    if frames_cache is not None and targets.issubset(frames_cache.keys()):
        return {idx: frames_cache[idx] for idx in targets}

    frames: Dict[int, np.ndarray] = {}
    if not targets or not video_path.exists():
        return frames

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return frames

    max_idx = max(targets)
    raw_idx = 0
    while raw_idx <= max_idx:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        if raw_idx in targets:
            frames[raw_idx] = frame_bgr
        raw_idx += 1
    cap.release()
    return frames


def draw_label_box(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.55,
    thickness: int = 1,
) -> None:
    """Draws a readable text pill with solid background."""
    text = _ascii_safe(text)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 5
    y_top = max(0, y - th - pad * 2)
    if y_top == 0:
        y = th + pad * 2
    x_right = min(img.shape[1] - 1, x + tw + pad * 2)
    cv2.rectangle(img, (x, y_top), (x_right, y), bg_color, -1)
    cv2.putText(img, text, (x + pad, y - pad), font, font_scale, text_color, thickness, cv2.LINE_AA)


def draw_clrnet_lanes(canvas: np.ndarray, detected_lanes: Dict[str, Any], line_thickness: int = 4) -> int:
    """Draws the 4 CLRNet 72-point lane curves matching `train_clrnet_lane.ipynb`."""
    vis_h, vis_w = canvas.shape[:2]
    drawn_count = 0
    for lname in ("left_outer", "left_inner", "right_inner", "right_outer"):
        ldata = detected_lanes.get(lname)
        if not ldata:
            continue
        pts_norm = ldata.get("points_normalized", [])
        color = LANE_COLOR_MAP_BGR.get(lname, (0, 255, 0))
        if len(pts_norm) >= 3:
            pts_px = [(int(round(float(px) * vis_w)), int(round(float(py) * vis_h))) for px, py in pts_norm]
            drawn_count += 1
            for k in range(len(pts_px) - 1):
                cv2.line(canvas, pts_px[k], pts_px[k + 1], color, line_thickness, cv2.LINE_AA)
    return drawn_count


def draw_road_surface_ultralytics(
    canvas: np.ndarray,
    road_markings: List[Dict[str, Any]],
    line_width: int = 2,
) -> np.ndarray:
    """Draws Branch 3 road surface markings matching `res.plot()` in `train_yolo26_road_surface.ipynb`."""
    if not road_markings:
        return canvas
    vis_h, vis_w = canvas.shape[:2]
    if HAS_ULTRA_ANNOTATOR:
        annotator = Annotator(canvas, line_width=line_width, example="WDL")
        for rm in road_markings:
            x1n, y1n, x2n, y2n = rm["bbox"]
            xyxy = [int(x1n * vis_w), int(y1n * vis_h), int(x2n * vis_w), int(y2n * vis_h)]
            code = rm.get("code") or ROAD_TYPE_TO_CODE.get(rm.get("type", ""), rm.get("type", "SURF"))
            cls_id = rm.get("cls_id", ROAD_SURFACE_CODE_TO_ID.get(code, 0))
            conf = rm.get("confidence")
            tid = rm.get("track_id")
            prefix = f"#{tid} {code}" if tid is not None else f"{code}"
            lbl = f"{prefix} {conf:.2f}" if conf is not None else prefix
            annotator.box_label(xyxy, lbl, color=ultra_colors(int(cls_id), True))
        return annotator.result()

    for rm in road_markings:
        x1n, y1n, x2n, y2n = rm["bbox"]
        x1, y1, x2, y2 = int(x1n * vis_w), int(y1n * vis_h), int(x2n * vis_w), int(y2n * vis_h)
        code = rm.get("code") or ROAD_TYPE_TO_CODE.get(rm.get("type", ""), rm.get("type", "SURF"))
        conf = rm.get("confidence")
        tid = rm.get("track_id")
        prefix = f"#{tid} {code}" if tid is not None else f"{code}"
        lbl = f"{prefix} {conf:.2f}" if conf is not None else prefix
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 200, 0), line_width)
        draw_label_box(canvas, lbl, x1, y1, (255, 200, 0), (0, 0, 0), font_scale=0.55, thickness=2)
    return canvas


def build_2x2_notebook_grid(
    tiles_with_titles: List[Tuple[np.ndarray, str]],
    main_header: str,
    tile_w: int = 960,
    tile_h: int = 540,
) -> np.ndarray:
    """Builds a 2x2 visual sheet with white subplot headers matching the training notebooks."""
    formatted_tiles: List[np.ndarray] = []
    for img_bgr, subtitle in tiles_with_titles[:4]:
        resized = cv2.resize(img_bgr, (tile_w, tile_h))
        title_bar = np.full((42, tile_w, 3), (250, 250, 250), dtype=np.uint8)
        cv2.putText(title_bar, subtitle, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (20, 20, 20), 2, cv2.LINE_AA)
        card = np.vstack([title_bar, resized])
        bordered = cv2.copyMakeBorder(card, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        formatted_tiles.append(bordered)

    th_full, tw_full = formatted_tiles[0].shape[:2] if formatted_tiles else (tile_h + 58, tile_w + 16)
    while len(formatted_tiles) < 4:
        formatted_tiles.append(np.full((th_full, tw_full, 3), (255, 255, 255), dtype=np.uint8))

    body = np.vstack([np.hstack([formatted_tiles[0], formatted_tiles[1]]), np.hstack([formatted_tiles[2], formatted_tiles[3]])])
    header = np.full((52, body.shape[1], 3), COLOR_HUD_BG, dtype=np.uint8)
    cv2.putText(header, main_header, (18, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.72, COLOR_TEXT_GREEN, 2, cv2.LINE_AA)
    return np.vstack([header, body])


# ==============================================================================
# SUB-STEP 1.1: FRAME SAMPLING VISUALIZATION
# ==============================================================================
def visualize_step_1_1(data_1_1: Dict[str, Any], vis_dir: Path, frames_cache: Optional[Dict[int, np.ndarray]] = None) -> None:
    reset_vis_dir(vis_dir)
    video_path = Path(data_1_1["video_path"])
    sampled = data_1_1.get("sampled_frames", [])
    # Show up to 16 evenly spaced sampled frames in a clean contact sheet
    picks = [sampled[int(round(k * (len(sampled) - 1) / max(1, min(16, len(sampled)) - 1)))] for k in range(min(16, len(sampled)))] if sampled else []
    f_map = decode_specific_frames(video_path, [p["frame_idx"] for p in picks], frames_cache)

    thumbs: List[np.ndarray] = []
    for p in picks:
        raw = f_map.get(int(p["frame_idx"]))
        th = cv2.resize(raw, (360, 202)) if raw is not None else np.zeros((202, 360, 3), dtype=np.uint8)
        cv2.rectangle(th, (0, 0), (360, 30), (18, 18, 22), -1)
        cv2.putText(
            th,
            f"Sample #{p['sampled_idx']:02d} | Frame {p['frame_idx']:04d} | t={p['timestamp']:.2f}s",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            COLOR_TEXT_WHITE,
            1,
            cv2.LINE_AA,
        )
        thumbs.append(th)

    if thumbs:
        cols = 4
        rows = int(np.ceil(len(thumbs) / float(cols)))
        while len(thumbs) < rows * cols:
            thumbs.append(np.zeros((202, 360, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack(thumbs[r * cols : (r + 1) * cols]) for r in range(rows)])
        meta = data_1_1.get("video_metadata", {})
        hdr = np.full((54, grid.shape[1], 3), COLOR_HUD_BG, dtype=np.uint8)
        cv2.putText(
            hdr,
            f"STEP 1.1 FRAME SAMPLING | Video: {data_1_1['video_id']} | {meta.get('native_fps')} FPS -> {meta.get('sampling_fps')} FPS ({meta.get('total_sampled_frames')} frames)",
            (16, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            COLOR_TEXT_GREEN,
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(vis_dir / "1.1_frame_sampling_contact_sheet.jpg"), np.vstack([hdr, grid]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])


# ==============================================================================
# SUB-STEP 1.2: SCENE CHUNKING VISUALIZATION
# ==============================================================================
def visualize_step_1_2(data_1_2: Dict[str, Any], vis_dir: Path, frames_cache: Optional[Dict[int, np.ndarray]] = None) -> None:
    reset_vis_dir(vis_dir)
    video_path = Path(data_1_2["video_path"])
    scenes = data_1_2.get("scenes", [])
    sampled_map = {int(f["frame_idx"]): f for f in data_1_2.get("sampled_frames", [])}
    f_map = decode_specific_frames(video_path, list(sampled_map.keys()), frames_cache)

    tile_w, tile_h = 640, 360
    scene_thumbs: List[np.ndarray] = []

    for scene in scenes:
        sid = int(scene["scene_id"])
        t_range = scene["timestamp_range"]
        f_indices = scene["frame_indices"]
        tiles: List[np.ndarray] = []
        for f_idx in f_indices:
            raw = f_map.get(int(f_idx))
            tile = cv2.resize(raw, (tile_w, tile_h)) if raw is not None else np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
            s_info = sampled_map.get(int(f_idx), {})
            cv2.rectangle(tile, (0, 0), (tile_w, 34), (20, 20, 20), -1)
            cv2.putText(
                tile,
                f"Scene #{sid:02d} | Frame: {f_idx} (Sample #{s_info.get('sampled_idx', 0)}) | t={s_info.get('timestamp', 0.0):.3f}s",
                (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.54,
                COLOR_TEXT_WHITE,
                1,
                cv2.LINE_AA,
            )
            tiles.append(tile)
        while len(tiles) < 4:
            tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
        grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
        hdr = np.full((48, grid.shape[1], 3), COLOR_HUD_BG, dtype=np.uint8)
        cv2.putText(
            hdr,
            f"STEP 1.2 SCENE CHUNKING | Scene #{sid:02d} (W={len(f_indices)}) | [{t_range[0]:.3f}s - {t_range[1]:.3f}s] | Frames: {f_indices}",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            COLOR_TEXT_GREEN,
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(vis_dir / f"scene_{sid:03d}.jpg"), np.vstack([hdr, grid]), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        th = cv2.resize(tiles[0], (320, 180))
        cv2.rectangle(th, (0, 150), (320, 180), (15, 15, 15), -1)
        cv2.putText(th, f"Scene {sid:02d} [{t_range[0]:.1f}s-{t_range[1]:.1f}s]", (8, 171), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_GREEN, 1, cv2.LINE_AA)
        scene_thumbs.append(th)

    if scene_thumbs:
        cols = 4
        rows = int(np.ceil(len(scene_thumbs) / float(cols)))
        while len(scene_thumbs) < rows * cols:
            scene_thumbs.append(np.zeros((180, 320, 3), dtype=np.uint8))
        body = np.vstack([np.hstack(scene_thumbs[r * cols : (r + 1) * cols]) for r in range(rows)])
        hdr = np.full((54, body.shape[1], 3), COLOR_HUD_BG, dtype=np.uint8)
        cv2.putText(
            hdr,
            f"STEP 1.2 SCENE CHUNKING OVERVIEW | Video: {data_1_2['video_id']} | Total Scenes: {len(scenes)} (W={data_1_2['video_metadata'].get('window_size', 4)})",
            (14, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            COLOR_TEXT_GREEN,
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(vis_dir / "1.2_scene_chunking_overview.jpg"), np.vstack([hdr, body]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])


# ==============================================================================
# SUB-STEP 2.1: TRAFFIC SIGN DETECTION (YOLOv26l + BYTETRACK)
# ==============================================================================
def visualize_step_2_1(data_2_1: Dict[str, Any], vis_dir: Path, frames_cache: Optional[Dict[int, np.ndarray]] = None) -> None:
    reset_vis_dir(vis_dir)
    video_path = Path(data_2_1["video_path"])
    fps = float(data_2_1.get("video_metadata", {}).get("sampling_fps", 12.0))
    frame_items = data_2_1.get("frame_detections", [])
    f_map = decode_specific_frames(video_path, [int(f["frame_idx"]) for f in frame_items], frames_cache)

    writer = None
    mp4_path = vis_dir / "2.1_traffic_sign_preview.mp4"
    vis_w, vis_h = 1280, 720
    event_tiles: List[Tuple[np.ndarray, str]] = []

    for f_info in frame_items:
        f_idx = int(f_info["frame_idx"])
        raw = f_map.get(f_idx)
        if raw is None:
            continue
        canvas = cv2.resize(raw, (vis_w, vis_h))
        dets = f_info.get("sign_detections", [])
        for obj in dets:
            x1n, y1n, x2n, y2n = obj["bbox_normalized"]
            x1, y1, x2, y2 = int(x1n * vis_w), int(y1n * vis_h), int(x2n * vis_w), int(y2n * vis_h)
            ok = bool(obj.get("yolo_confident", True))
            col = COLOR_SIGN if ok else COLOR_CANDIDATE
            lbl = f"ID:{obj['track_id']} | {obj['yolo_code']} {obj['confidence']:.2f}" if ok else f"ID:{obj['track_id']} | {obj['yolo_code']} ({obj['confidence']:.2f} -> DINOv2)"
            cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 3 if ok else 2)
            draw_label_box(canvas, lbl, x1, y1, col, (0, 0, 0), font_scale=0.54, thickness=2)

        hud = np.full((52, vis_w, 3), COLOR_HUD_BG, dtype=np.uint8)
        cv2.putText(
            hud,
            f"STEP 2.1 TRAFFIC SIGN DETECTION (YOLOv26l + ByteTrack) | Frame: {f_idx} (t={f_info['timestamp']:.2f}s) | Detections: {len(dets)}",
            (16, 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            COLOR_TEXT_GREEN if dets else COLOR_TEXT_WHITE,
            2,
            cv2.LINE_AA,
        )
        out_frame = np.vstack([hud, canvas])
        if writer is None:
            writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_frame.shape[1], out_frame.shape[0]))
        writer.write(out_frame)
        if dets:
            cv2.imwrite(str(vis_dir / f"frame_{f_idx:05d}_signs.jpg"), out_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            event_tiles.append((canvas, f"frame_{f_idx:05d}.jpg | Traffic Signs: {len(dets)}"))

    if writer is not None:
        writer.release()

    if event_tiles:
        picks = [event_tiles[int(round(k * (len(event_tiles) - 1) / max(1, min(4, len(event_tiles)) - 1)))] for k in range(min(4, len(event_tiles)))]
        grid = build_2x2_notebook_grid(picks, f"STEP 2.1 TRAFFIC SIGN DETECTION (YOLOv26l) | Video: {data_2_1['video_id']}")
        cv2.imwrite(str(vis_dir / "2.1_traffic_sign_grid.jpg"), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


# ==============================================================================
# SUB-STEP 2.2: TRAFFIC LIGHT DETECTION (YOLOv26 + BYTETRACK)
# ==============================================================================
def visualize_step_2_2(data_2_2: Dict[str, Any], vis_dir: Path, frames_cache: Optional[Dict[int, np.ndarray]] = None) -> None:
    reset_vis_dir(vis_dir)
    video_path = Path(data_2_2["video_path"])
    fps = float(data_2_2.get("video_metadata", {}).get("sampling_fps", 12.0))
    frame_items = data_2_2.get("frame_detections", [])
    f_map = decode_specific_frames(video_path, [int(f["frame_idx"]) for f in frame_items], frames_cache)

    writer = None
    mp4_path = vis_dir / "2.2_traffic_light_preview.mp4"
    vis_w, vis_h = 1280, 720
    sample_tiles: List[Tuple[np.ndarray, str]] = []

    for f_info in frame_items:
        f_idx = int(f_info["frame_idx"])
        raw = f_map.get(f_idx)
        if raw is None:
            continue
        canvas = cv2.resize(raw, (vis_w, vis_h))
        dets = f_info.get("light_detections", [])
        for obj in dets:
            x1n, y1n, x2n, y2n = obj["bbox_normalized"]
            x1, y1, x2, y2 = int(x1n * vis_w), int(y1n * vis_h), int(x2n * vis_w), int(y2n * vis_h)
            lbl = f"ID:{obj['track_id']} | {obj['yolo_code']} {obj['confidence']:.2f}"
            cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_LIGHT, 3)
            draw_label_box(canvas, lbl, x1, y1, COLOR_LIGHT, (0, 0, 0), font_scale=0.55, thickness=2)

        hud = np.full((52, vis_w, 3), COLOR_HUD_BG, dtype=np.uint8)
        cv2.putText(
            hud,
            f"STEP 2.2 TRAFFIC LIGHT DETECTION (YOLOv26 + ByteTrack) | Frame: {f_idx} (t={f_info['timestamp']:.2f}s) | Lights: {len(dets)}",
            (16, 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            COLOR_TEXT_GREEN if dets else COLOR_TEXT_WHITE,
            2,
            cv2.LINE_AA,
        )
        out_frame = np.vstack([hud, canvas])
        if writer is None:
            writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_frame.shape[1], out_frame.shape[0]))
        writer.write(out_frame)
        sample_tiles.append((canvas, f"frame_{f_idx:05d}.jpg | Traffic Lights: {len(dets)}"))

    if writer is not None:
        writer.release()

    if sample_tiles:
        active = [t for t in sample_tiles if not t[1].endswith(": 0")]
        pool = active if len(active) >= 4 else sample_tiles
        picks = [pool[int(round(k * (len(pool) - 1) / max(1, min(4, len(pool)) - 1)))] for k in range(min(4, len(pool)))]
        grid = build_2x2_notebook_grid(picks, f"STEP 2.2 TRAFFIC LIGHT DETECTION | Video: {data_2_2['video_id']} (Total Tracks: {data_2_2.get('total_light_tracks', 0)})")
        cv2.imwrite(str(vis_dir / "2.2_traffic_light_grid.jpg"), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


# ==============================================================================
# SUB-STEP 2.3: LANE & EGO-OFFSET (CLRNET + OPTICAL FLOW TRACKER)
# ==============================================================================
def visualize_step_2_3(data_2_3: Dict[str, Any], vis_dir: Path, frames_cache: Optional[Dict[int, np.ndarray]] = None) -> None:
    reset_vis_dir(vis_dir)
    video_path = Path(data_2_3["video_path"])
    fps = float(data_2_3.get("video_metadata", {}).get("sampling_fps", 12.0))
    frame_items = data_2_3.get("frame_lanes", [])
    f_map = decode_specific_frames(video_path, [int(f["frame_idx"]) for f in frame_items], frames_cache)

    writer = None
    mp4_path = vis_dir / "2.3_lane_tracking_preview.mp4"
    vis_w, vis_h = 1280, 720
    lane_tiles: List[Tuple[np.ndarray, str]] = []

    for f_info in frame_items:
        f_idx = int(f_info["frame_idx"])
        raw = f_map.get(f_idx)
        if raw is None:
            continue
        canvas = cv2.resize(raw, (vis_w, vis_h))
        ego = f_info.get("ego_position", {})
        det_lanes = ego.get("detected_lanes", {})
        n_lanes = draw_clrnet_lanes(canvas, det_lanes, line_thickness=5)

        has_bwd = any(v.get("tracking_mode") == "backward_coasting" for v in det_lanes.values())
        has_bi = any(v.get("tracking_mode") == "bidirectional_coasting" for v in det_lanes.values())
        has_fwd = any(v.get("tracking_mode") in ("coasting", "forward_coasting") for v in det_lanes.values())
        if has_bi:
            mode_str = "Bi-Coasting"
        elif has_bwd:
            mode_str = "Bwd-Coasting"
        elif has_fwd:
            mode_str = "Fwd-Coasting"
        else:
            mode_str = "Locked" if n_lanes > 0 else "None"
        l_status = ego.get("lane_status", "unknown")
        offset_px = float(ego.get("offset_pixels", 0.0))

        hud = np.full((56, vis_w, 3), COLOR_HUD_BG, dtype=np.uint8)
        cv2.putText(
            hud,
            f"STEP 2.3 LANE & EGO-OFFSET (CLRNet + Optical Flow Tracker) | Frame: {f_idx} | Lanes: {n_lanes}/4 ({mode_str}) | Offset: {offset_px:+.2f}px ({l_status})",
            (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            COLOR_TEXT_GREEN if l_status == "center_aligned" else COLOR_TEXT_WARN,
            2,
            cv2.LINE_AA,
        )
        out_frame = np.vstack([hud, canvas])
        if writer is None:
            writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_frame.shape[1], out_frame.shape[0]))
        writer.write(out_frame)
        lane_tiles.append((canvas, f"frame_{f_idx:05d}.jpg (t={f_info['timestamp']:.2f}s) | Detected Lanes: {n_lanes}/4"))

    if writer is not None:
        writer.release()

    if lane_tiles:
        active = [t for t in lane_tiles if not t[1].endswith("0/4")]
        pool = active if len(active) >= 4 else lane_tiles
        picks = [pool[int(round(k * (len(pool) - 1) / max(1, min(4, len(pool)) - 1)))] for k in range(min(4, len(pool)))]
        grid = build_2x2_notebook_grid(
            picks,
            f"STEP 2.3 CLRNET LANE DETECTION & TRACKING | Video: {data_2_3['video_id']} (Left Outer / Left Inner / Right Inner / Right Outer)",
        )
        cv2.imwrite(str(vis_dir / "2.3_lane_clrnet_grid.jpg"), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


# ==============================================================================
# SUB-STEP 2.4: ROAD SURFACE MARKING (YOLOv26)
# ==============================================================================
def visualize_step_2_4(data_2_4: Dict[str, Any], vis_dir: Path, frames_cache: Optional[Dict[int, np.ndarray]] = None) -> None:
    reset_vis_dir(vis_dir)
    video_path = Path(data_2_4["video_path"])
    fps = float(data_2_4.get("video_metadata", {}).get("sampling_fps", 12.0))
    frame_items = data_2_4.get("frame_road_markings", [])
    f_map = decode_specific_frames(video_path, [int(f["frame_idx"]) for f in frame_items], frames_cache)

    writer = None
    mp4_path = vis_dir / "2.4_road_surface_preview.mp4"
    vis_w, vis_h = 1280, 720
    surf_tiles: List[Tuple[np.ndarray, str]] = []

    for f_info in frame_items:
        f_idx = int(f_info["frame_idx"])
        raw = f_map.get(f_idx)
        if raw is None:
            continue
        canvas = cv2.resize(raw, (vis_w, vis_h))
        rms = f_info.get("road_markings", [])
        canvas = draw_road_surface_ultralytics(canvas, rms, line_width=3)

        hud = np.full((52, vis_w, 3), COLOR_HUD_BG, dtype=np.uint8)
        cv2.putText(
            hud,
            f"STEP 2.4 ROAD SURFACE MARKING (YOLOv26) | Frame: {f_idx} (t={f_info['timestamp']:.2f}s) | Markings: {len(rms)}",
            (16, 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            COLOR_TEXT_GREEN if rms else COLOR_TEXT_WHITE,
            2,
            cv2.LINE_AA,
        )
        out_frame = np.vstack([hud, canvas])
        if writer is None:
            writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_frame.shape[1], out_frame.shape[0]))
        writer.write(out_frame)
        surf_tiles.append((canvas, f"frame_{f_idx:05d}.jpg (t={f_info['timestamp']:.2f}s) | Detected Markings: {len(rms)}"))

    if writer is not None:
        writer.release()

    if surf_tiles:
        active = [t for t in surf_tiles if not t[1].endswith(": 0")]
        pool = active if len(active) >= 4 else surf_tiles
        picks = [pool[int(round(k * (len(pool) - 1) / max(1, min(4, len(pool)) - 1)))] for k in range(min(4, len(pool)))]
        grid = build_2x2_notebook_grid(picks, f"STEP 2.4 YOLOv26 ROAD SURFACE MARKING | Video: {data_2_4['video_id']}")
        cv2.imwrite(str(vis_dir / "2.4_road_surface_grid.jpg"), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


# ==============================================================================
# SUB-STEP 3.1: OPTIMAL FRAME SCORING S(f) CURVES
# ==============================================================================
def visualize_step_3_1(data_3_1: Dict[str, Any], vis_dir: Path) -> None:
    reset_vis_dir(vis_dir)
    scored_tracks = data_3_1.get("scored_tracks", [])
    alpha = data_3_1.get("alpha", 0.6)
    cards: List[np.ndarray] = []

    for tr in scored_tracks:
        tid = tr["track_id"]
        card = np.full((260, 1000, 3), (30, 30, 36), dtype=np.uint8)
        cv2.rectangle(card, (0, 0), (1000, 44), COLOR_HUD_BG, -1)
        tag = "YOLOv26l Confident" if tr.get("yolo_confident", True) else "Candidate -> DINOv2"
        cv2.putText(
            card,
            f"STEP 3.1 OPTIMAL FRAME SCORING | Track #{tid} ({tr['yolo_code']} - {tag}) | Best Frame: #{tr['best_frame_idx']} (S={tr['best_optimal_score_S']:.3f})",
            (14, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            COLOR_TEXT_GREEN,
            2,
            cv2.LINE_AA,
        )
        chart_x, chart_y, chart_w, chart_h = 25, 58, 950, 182
        cv2.rectangle(card, (chart_x, chart_y), (chart_x + chart_w, chart_y + chart_h), (18, 18, 22), -1)
        cv2.putText(
            card,
            f"S(f) = {alpha}*NormArea + {1.0-alpha:.1f}*NormSharpness  |  Best Sharpness={tr['best_sharpness_score']:.1f}, Best Area={tr['best_area_pixels']:.0f}px",
            (chart_x + 14, chart_y + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            COLOR_TEXT_WHITE,
            1,
            cv2.LINE_AA,
        )
        apps = tr.get("all_scored_appearances", [])[:28]
        if apps:
            bar_w = max(10, min(32, (chart_w - 40) // max(1, len(apps))))
            for b_i, app in enumerate(apps):
                sv = float(app.get("optimal_score_S", 0.0))
                bh = int(round(sv * (chart_h - 60)))
                bx1 = chart_x + 20 + b_i * bar_w
                by2 = chart_y + chart_h - 22
                by1 = by2 - bh
                col = COLOR_TEXT_GREEN if app["frame_idx"] == tr["best_frame_idx"] else COLOR_SIGN
                cv2.rectangle(card, (bx1, by1), (bx1 + bar_w - 4, by2), col, -1)
                cv2.putText(card, str(app["frame_idx"]), (bx1, by2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
        cards.append(card)

    summary = np.vstack(cards) if cards else np.full((180, 1000, 3), COLOR_HUD_BG, dtype=np.uint8)
    cv2.imwrite(str(vis_dir / "3.1_optimal_frame_scoring_summary.jpg"), summary, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


# ==============================================================================
# SUB-STEP 3.2: OPTIMAL CROP EXTRACTION GALLERY
# ==============================================================================
def visualize_step_3_2(data_3_2: Dict[str, Any], vis_dir: Path) -> None:
    reset_vis_dir(vis_dir)
    tracks = data_3_2.get("extracted_tracks", [])
    cards: List[np.ndarray] = []

    for tr in tracks:
        tid = tr["track_id"]
        card = np.full((310, 900, 3), (28, 28, 34), dtype=np.uint8)
        cv2.rectangle(card, (0, 0), (900, 44), COLOR_HUD_BG, -1)
        cv2.putText(
            card,
            f"STEP 3.2 OPTIMAL CROP EXTRACTION | Track #{tid} ({tr['yolo_code']}) | Extracted Top-{len(tr.get('top_crops', []))} Crops",
            (14, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            COLOR_TEXT_GREEN,
            2,
            cv2.LINE_AA,
        )
        for idx, cp in enumerate(tr.get("top_crops", [])[:2]):
            x_off = 24 + idx * 430
            c_path = Path(cp.get("crop_path", ""))
            c_img = cv2.imread(str(c_path)) if c_path.exists() else None
            c_vis = cv2.resize(c_img, (200, 200)) if c_img is not None else np.zeros((200, 200, 3), dtype=np.uint8)
            b_col = COLOR_TEXT_GREEN if idx == 0 else COLOR_SIGN
            cv2.rectangle(c_vis, (0, 0), (199, 199), b_col, 3)
            card[62:262, x_off : x_off + 200] = c_vis
            cv2.putText(card, f"Rank #{cp['rank']} (Frame {cp['frame_idx']})", (x_off + 212, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.52, b_col, 2, cv2.LINE_AA)
            cv2.putText(card, f"S(f) = {cp['optimal_score_S']:.3f}", (x_off + 212, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
            cv2.putText(card, f"Sharp = {cp['sharpness_score']:.1f}", (x_off + 212, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
            cv2.putText(card, f"Area = {cp['area_pixels']:.0f} px", (x_off + 212, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
        cards.append(card)

    summary = np.vstack(cards) if cards else np.full((180, 900, 3), COLOR_HUD_BG, dtype=np.uint8)
    cv2.imwrite(str(vis_dir / "3.2_extracted_crops_gallery.jpg"), summary, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


# ==============================================================================
# SUB-STEP 4.1: DINOV2 SIGN VERIFICATION & DISCARD AUDIT
# ==============================================================================
def visualize_step_4_1(data_4_1: Dict[str, Any], vis_dir: Path) -> None:
    reset_vis_dir(vis_dir)
    verified = data_4_1.get("verified_tracks", [])
    discarded = data_4_1.get("discarded_tracks", [])
    cards: List[np.ndarray] = []

    for tr in verified:
        tid = tr["track_id"]
        card = np.full((260, 1050, 3), (28, 28, 34), dtype=np.uint8)
        cv2.rectangle(card, (0, 0), (1050, 44), COLOR_HUD_BG, -1)
        cv2.putText(
            card,
            f"STEP 4.1 DINOV2 SIGN VERIFICATION | VERIFIED Track #{tid} -> Final Code: {tr['final_code']} ({tr['class']}) | Source: {tr['identification_source']}",
            (14, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            COLOR_TEXT_GREEN,
            2,
            cv2.LINE_AA,
        )
        c_path = Path(tr.get("best_crop_path", ""))
        c_img = cv2.imread(str(c_path)) if c_path.exists() else None
        c_vis = cv2.resize(c_img, (185, 185)) if c_img is not None else np.zeros((185, 185, 3), dtype=np.uint8)
        card[58:243, 20:205] = c_vis

        cv2.putText(card, f"YOLOv26l Proposal : {tr['yolo_code']} (max_conf = {tr.get('max_yolo_confidence', 0.0):.2f})", (230, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.54, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
        matches = tr.get("dinov2_top_matches", [])
        if matches:
            for m_i, m in enumerate(matches[:3]):
                cv2.putText(
                    card,
                    _ascii_safe(f"DINOv2 Rank #{m['rank']}    : {m['code']} | Sim = {m['similarity']:.4f} | {m.get('category', '')}"),
                    (230, 128 + m_i * 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    COLOR_TEXT_GREEN if m_i == 0 else COLOR_SIGN,
                    1,
                    cv2.LINE_AA,
                )
        else:
            cv2.putText(card, "DINOv2 Retrieval  : N/A (Traffic Light Track)", (230, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_LIGHT, 1, cv2.LINE_AA)
        cards.append(card)

    if discarded:
        disc_h = 58 + 30 * len(discarded)
        disc_panel = np.full((disc_h, 1050, 3), (22, 20, 28), dtype=np.uint8)
        cv2.putText(
            disc_panel,
            f"STEP 4.1 DISCARDED CANDIDATES (Failed YOLOv26l & DINOv2): {len(discarded)} false-positive track(s) removed",
            (16, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            COLOR_TEXT_RED,
            2,
            cv2.LINE_AA,
        )
        for d_i, dt in enumerate(discarded):
            cv2.putText(
                disc_panel,
                f" - [DISCARDED] Track #{dt['track_id']} (Frame {dt['best_frame_idx']}): YOLO={dt['yolo_code']} ({dt['max_yolo_confidence']:.2f}) | DINOv2={dt.get('dinov2_top1_code')} (sim={dt.get('dinov2_similarity', 0.0):.4f})",
                (20, 68 + d_i * 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.47,
                COLOR_TEXT_WHITE,
                1,
                cv2.LINE_AA,
            )
        cards.append(disc_panel)

    summary = np.vstack(cards) if cards else np.full((180, 1050, 3), COLOR_HUD_BG, dtype=np.uint8)
    cv2.imwrite(str(vis_dir / "4.1_dinov2_verification_summary.jpg"), summary, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


# ==============================================================================
# SUB-STEP 4.2: DBNET TEXT DETECTION POLYGONS
# ==============================================================================
def visualize_step_4_2(data_4_2: Dict[str, Any], vis_dir: Path) -> None:
    reset_vis_dir(vis_dir)
    tracks = data_4_2.get("tracks_with_text_boxes", [])
    cards: List[np.ndarray] = []

    for tr in tracks:
        tid = tr["track_id"]
        card = np.full((250, 950, 3), (28, 28, 34), dtype=np.uint8)
        cv2.rectangle(card, (0, 0), (950, 44), COLOR_HUD_BG, -1)
        lines = tr.get("dbnet_detected_lines", [])
        cv2.putText(
            card,
            f"STEP 4.2 DBNET TEXT DETECTION | Track #{tid} [{tr['final_code']}] | Detected Text Regions: {len(lines)}",
            (14, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            COLOR_TEXT_GREEN,
            2,
            cv2.LINE_AA,
        )
        c_path = Path(tr.get("best_crop_path", ""))
        c_img = cv2.imread(str(c_path)) if c_path.exists() else None
        if c_img is not None:
            for ln in lines:
                lx1, ly1, lx2, ly2 = ln["line_bbox"]
                cv2.rectangle(c_img, (lx1, ly1), (lx2, ly2), (0, 255, 0), 2)
            c_vis = cv2.resize(c_img, (180, 180))
        else:
            c_vis = np.zeros((180, 180, 3), dtype=np.uint8)
        card[56:236, 20:200] = c_vis

        if lines:
            for idx, ln in enumerate(lines[:4]):
                cv2.putText(
                    card,
                    f"Line #{idx+1}: bbox={ln['line_bbox']} | DBNet score={ln['dbnet_score']:.4f}",
                    (225, 92 + idx * 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    COLOR_TEXT_GREEN,
                    1,
                    cv2.LINE_AA,
                )
        else:
            cv2.putText(
                card,
                "DBNet Result: 0 text polygons detected (Symbol / Arrow Traffic Sign)",
                (225, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.54,
                COLOR_TEXT_WHITE,
                1,
                cv2.LINE_AA,
            )
        cards.append(card)

    summary = np.vstack(cards) if cards else np.full((180, 950, 3), COLOR_HUD_BG, dtype=np.uint8)
    cv2.imwrite(str(vis_dir / "4.2_dbnet_text_detection_summary.jpg"), summary, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


# ==============================================================================
# SUB-STEP 4.3: VIETOCR TEXT RECOGNITION
# ==============================================================================
def visualize_step_4_3(data_4_3: Dict[str, Any], vis_dir: Path) -> None:
    reset_vis_dir(vis_dir)
    tracks = data_4_3.get("tracks_with_ocr", [])
    cards: List[np.ndarray] = []

    for tr in tracks:
        tid = tr["track_id"]
        card = np.full((250, 950, 3), (28, 28, 34), dtype=np.uint8)
        cv2.rectangle(card, (0, 0), (950, 44), COLOR_HUD_BG, -1)
        ocr_txt = _ascii_safe(tr.get("ocr_text", ""))
        cv2.putText(
            card,
            f"STEP 4.3 VIETOCR RECOGNITION | Track #{tid} [{tr['final_code']}] | OCR Text: \"{ocr_txt or '(Empty)'}\"",
            (14, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            COLOR_TEXT_GREEN,
            2,
            cv2.LINE_AA,
        )
        c_path = Path(tr.get("best_crop_path", ""))
        c_img = cv2.imread(str(c_path)) if c_path.exists() else None
        c_vis = cv2.resize(c_img, (180, 180)) if c_img is not None else np.zeros((180, 180, 3), dtype=np.uint8)
        card[56:236, 20:200] = c_vis

        rec_lines = tr.get("ocr_detected_lines", [])
        if rec_lines:
            for idx, ln in enumerate(rec_lines[:4]):
                cv2.putText(
                    card,
                    _ascii_safe(f"Line #{idx+1} {ln['line_bbox']}: \"{ln.get('text', '')}\""),
                    (225, 95 + idx * 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    (100, 230, 255),
                    1,
                    cv2.LINE_AA,
                )
        else:
            cv2.putText(card, "VietOCR Result: \"\" (No text content on symbol sign)", (225, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.54, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
        cards.append(card)

    summary = np.vstack(cards) if cards else np.full((180, 950, 3), COLOR_HUD_BG, dtype=np.uint8)
    cv2.imwrite(str(vis_dir / "4.3_vietocr_recognition_summary.jpg"), summary, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


# ==============================================================================
# SUB-STEP 4.4: REGEX LEGAL RULE PARSING
# ==============================================================================
def visualize_step_4_4(data_4_4: Dict[str, Any], vis_dir: Path) -> None:
    reset_vis_dir(vis_dir)
    tracks = data_4_4.get("identified_tracks", [])
    cards: List[np.ndarray] = []

    for tr in tracks:
        tid = tr["track_id"]
        attrs = tr.get("attributes", {})
        rules = attrs.get("parsed_rules", [])
        card = np.full((260, 1000, 3), (28, 28, 34), dtype=np.uint8)
        cv2.rectangle(card, (0, 0), (1000, 44), COLOR_HUD_BG, -1)
        cv2.putText(
            card,
            f"STEP 4.4 REGEX RULE PARSING | Track #{tid} | Code: {attrs.get('code')} ({tr['class']})",
            (14, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            COLOR_TEXT_GREEN,
            2,
            cv2.LINE_AA,
        )
        c_path = Path(tr.get("best_crop_path", ""))
        c_img = cv2.imread(str(c_path)) if c_path.exists() else None
        c_vis = cv2.resize(c_img, (185, 185)) if c_img is not None else np.zeros((185, 185, 3), dtype=np.uint8)
        card[58:243, 20:205] = c_vis

        cv2.putText(card, f"1. Final QCVN Code : {attrs.get('code')} (Source: {attrs.get('identification_source')})", (230, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.54, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
        cv2.putText(card, _ascii_safe(f"2. Input OCR Text  : \"{tr.get('ocr_text', '') or '(None)'}\""), (230, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (100, 230, 255), 1, cv2.LINE_AA)
        cv2.putText(
            card,
            _ascii_safe(f"3. Parsed Rules    : {rules if rules else '[] (Standard QCVN sign without extra numeric sub-plate)'}"),
            (230, 172),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            COLOR_TEXT_GREEN if rules else COLOR_SIGN,
            1,
            cv2.LINE_AA,
        )
        cards.append(card)

    summary = np.vstack(cards) if cards else np.full((180, 1000, 3), COLOR_HUD_BG, dtype=np.uint8)
    cv2.imwrite(str(vis_dir / "4.4_regex_rule_parsing_summary.jpg"), summary, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


# ==============================================================================
# SUB-STEP 5.1: FINAL SCENE EXPORT DASHBOARD & VIDEO
# ==============================================================================
def visualize_step_5_1(
    final_video_json: Dict[str, Any],
    vis_dir: Path,
    frame_geometry_map: Optional[Dict[int, Dict[str, Any]]] = None,
    frames_cache: Optional[Dict[int, np.ndarray]] = None,
) -> None:
    reset_vis_dir(vis_dir)
    video_path = Path(final_video_json["video_path"])
    scenes = final_video_json.get("scenes", [])
    sampling_fps = float(final_video_json.get("video_metadata", {}).get("sampling_fps", 12.0))

    identified_ids = {int(obj["track_id"]) for sc in scenes for obj in sc.get("tracked_objects", [])}
    all_f_indices = [f_idx for sc in scenes for f_idx in sc.get("frame_indices", [])]
    f_map = decode_specific_frames(video_path, all_f_indices, frames_cache)

    mp4_path = vis_dir / "5.1_final_dashboard.mp4"
    writer = None

    for sc in scenes:
        sid = int(sc["scene_id"])
        t_range = sc["timestamp_range"]
        f_indices = sc.get("frame_indices", [])
        ego = sc.get("ego_position", {})
        tracked_objs = sc.get("tracked_objects", [])
        road_marks = sc.get("road_markings", [])
        scene_obj_map = {int(o["track_id"]): o for o in tracked_objs}

        for f_idx in f_indices:
            raw_bgr = f_map.get(int(f_idx))
            if raw_bgr is None:
                continue

            vis_w, vis_h = 1280, 720
            canvas = cv2.resize(raw_bgr, (vis_w, vis_h))
            geom = frame_geometry_map.get(int(f_idx), {}) if frame_geometry_map else {}

            # 1. Branch 2: Tracked CLRNet 4-color lane curves
            if geom.get("detected_lanes"):
                draw_clrnet_lanes(canvas, geom["detected_lanes"], line_thickness=4)

            # 2. Branch 3: Ultralytics Road Surface Markings
            marks_to_draw = geom.get("road_markings") if "road_markings" in geom else road_marks
            canvas = draw_road_surface_ultralytics(canvas, marks_to_draw or [], line_width=2)

            # 3. Branch 1: Verified Signs & Lights
            if geom.get("frame_boxes"):
                for det in geom["frame_boxes"]:
                    tid = int(det["track_id"])
                    if tid not in identified_ids or tid not in scene_obj_map:
                        continue
                    v_obj = scene_obj_map[tid]
                    x1n, y1n, x2n, y2n = det["bbox_normalized"]
                    x1, y1, x2, y2 = int(x1n * vis_w), int(y1n * vis_h), int(x2n * vis_w), int(y2n * vis_h)
                    code = v_obj.get("attributes", {}).get("code", "")
                    ocr = v_obj.get("ocr_text", "")
                    lbl = f"ID:{tid} [{code}] {v_obj['class']}" + (f" | OCR: {ocr}" if ocr else "")
                    col = COLOR_LIGHT if v_obj["class"].startswith("traffic_light") else COLOR_SIGN
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 3)
                    draw_label_box(canvas, lbl, x1, y1, col, (0, 0, 0), font_scale=0.55, thickness=2)
            else:
                for obj in tracked_objs:
                    x1n, y1n, x2n, y2n = obj["bbox_normalized"]
                    x1, y1, x2, y2 = int(x1n * vis_w), int(y1n * vis_h), int(x2n * vis_w), int(y2n * vis_h)
                    code = obj.get("attributes", {}).get("code", "")
                    ocr = obj.get("ocr_text", "")
                    lbl = f"ID:{obj['track_id']} [{code}] {obj['class']}" + (f" | OCR: {ocr}" if ocr else "")
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_SIGN, 3)
                    draw_label_box(canvas, lbl, x1, y1, COLOR_SIGN, (0, 0, 0), font_scale=0.55, thickness=2)

            panel = np.full((110, vis_w, 3), COLOR_HUD_BG, dtype=np.uint8)
            l_status = ego.get("lane_status", "unknown")
            l_col = COLOR_TEXT_GREEN if l_status == "center_aligned" else COLOR_TEXT_WARN
            cv2.putText(
                panel,
                f"STEP 5.1 FINAL SCENE EXPORT | Video: {final_video_json['video_id']} | Scene #{sid:02d} [{t_range[0]:.2f}s - {t_range[1]:.2f}s] | Frame: {f_idx}",
                (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                COLOR_TEXT_GREEN,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                panel,
                f"ego_position: {{ offset_pixels: {ego.get('offset_pixels', 0.0):+.2f}, lane_status: \"{l_status}\" }}",
                (16, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                l_col,
                1,
                cv2.LINE_AA,
            )
            objs_summary = ", ".join([f"{{id:{o['track_id']}, code:\"{o.get('attributes', {}).get('code')}\", ocr:\"{o.get('ocr_text', '')}\"}}" for o in tracked_objs]) or "[]"
            marks_summary = ", ".join([f"\"{m['type']}\"" for m in road_marks]) or "[]"
            cv2.putText(
                panel,
                f"tracked_objects: {objs_summary}   |   road_markings: [{marks_summary}]",
                (16, 92),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                COLOR_TEXT_WHITE,
                1,
                cv2.LINE_AA,
            )

            dashboard_frame = np.vstack([panel, canvas])
            if writer is None:
                writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), sampling_fps, (dashboard_frame.shape[1], dashboard_frame.shape[0]))
            writer.write(dashboard_frame)

            if f_idx == f_indices[0]:
                tag = "_ACTIVE" if (tracked_objs or road_marks) else ""
                cv2.imwrite(str(vis_dir / f"scene_{sid:03d}_summary{tag}.jpg"), dashboard_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    if writer is not None:
        writer.release()
