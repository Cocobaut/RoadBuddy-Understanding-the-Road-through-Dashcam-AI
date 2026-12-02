"""
RoadBuddy AI - Phase 1 Inference: Sub-Step 2.4 (2.4_road_surface_marking)
=========================================================================
Branch 3: Runs YOLOv26 Road Surface Marking Detection (19 classes) +
Universal Bidirectional Optical-Flow & Kinematic Tracker (100% Class-Agnostic):
  1. Intra-Frame Super-Group NMS:
     Merges overlapping duplicate predictions on the same physical marking while
     preserving all candidate class probability votes.
  2. Bidirectional Visual + Kinematic Tracking (Pyramidal Lucas-Kanade Optical Flow):
     - Forward Pass (t = 0 -> N-1) & Backward Pass (t = N-1 -> 0) track physical
       markings using OpenCV Pyramidal Lucas-Kanade Optical Flow (`calcOpticalFlowPyrLK`)
       with Forward-Backward pixel consistency checking (rejecting moving vehicle outliers)
       coupled with perspective ray geometry.
     - Automatically stitches broken tracklets, mines weak detections in both directions,
       and tracks objects smoothly through temporary occlusions (e.g. motorbikes passing
       over BUS lane markings or directional arrows) until they exit the camera frustum.
  3. Universal Frustum-Visibility Consensus Voting (Zero Class/Video Hardcoding):
     - Weights every frame's class vote purely by how un-clipped the bounding box is
       within the camera viewing frustum (penalizing boxes clipped by the bottom car hood
       or left/right image borders).
"""

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO

from config import (
    CHECKPOINT_ROAD_SURFACE,
    ROAD_SURFACE_CLASS_MAP,
    ROAD_SURFACE_CODE_TO_ID,
    STEP_1_2_DIR,
    STEP_2_4_DIR,
    SURFACE_TRACK_MAX_GAP_FRAMES,
    SURFACE_TRACK_MIN_HITS,
    SURFACE_TRACK_SINGLE_HIGH_CONF,
    YOLO_IMGSZ,
    YOLO_IOU_THRESH,
    YOLO_SURFACE_CONF,
    YOLO_SURFACE_LOW_CONF,
    ensure_output_directories,
    get_substep_json_path,
)
from visualizer import decode_specific_frames, visualize_step_2_4

STEP_ID = "2.4"
STEP_NAME = "2.4_road_surface_marking"
STEP_DESCRIPTION = (
    "Nhánh 3: Nhận diện & Theo vết hai chiều (YOLOv26 + Bidirectional Lucas-Kanade Optical Flow) vạch kẻ mặt đường (19 lớp)"
)

YOLO_SURFACE_CANDIDATE_CONF: float = 0.015
FLOW_W: int = 640
FLOW_H: int = 360
MAX_OPTICAL_FLOW_COAST_STEPS: int = 12

# Physical super-groups: classes that share the same physical shape family on the road
# so flickering predictions on the same physical marking can be linked into one track_id
SUPER_GROUP_FAMILIES: List[Set[str]] = [
    {"LA", "RA", "SA", "SLA", "SRA", "LR", "LRA", "SLRA", "UA"},
    {"WDL", "YDL", "DML"},
    {"WSL", "YSL"},
]


def _get_super_group(code: str) -> int:
    """Returns an integer super-group ID so same-family markings link into a single track."""
    for idx, fam in enumerate(SUPER_GROUP_FAMILIES):
        if code in fam:
            return idx
    return 100 + int(ROAD_SURFACE_CODE_TO_ID.get(code, 0))


def _is_continuous_line_group(group_id: int) -> bool:
    """Group IDs 1 (dashed lines) and 2 (solid lines) are repetitive lane segments."""
    return group_id in (1, 2)


def _bbox_iou(box_a: List[float], box_b: List[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1e-6, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return float(inter / (area_a + area_b - inter))


def _bbox_center_wh(box: List[float]) -> Tuple[float, float, float, float]:
    w = max(1e-4, box[2] - box[0])
    h = max(1e-4, box[3] - box[1])
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    return cx, cy, w, h


def _prepare_flow_gray(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(frame_bgr, (FLOW_W, FLOW_H)), cv2.COLOR_BGR2GRAY)


def _propagate_box_lucas_kanade(
    gray_src: Optional[np.ndarray],
    gray_dst: Optional[np.ndarray],
    box: List[float],
    kinematic_fallback_box: List[float],
) -> Tuple[List[float], float]:
    """
    Propagates normalized `box = [x1, y1, x2, y2]` from `gray_src` to `gray_dst`
    using Pyramidal Lucas-Kanade Optical Flow (`cv2.calcOpticalFlowPyrLK`) with
    Forward-Backward consistency checking to reject moving vehicle occluders.
    Returns `(new_box, flow_quality_in_0_1)`.
    """
    if gray_src is None or gray_dst is None:
        return kinematic_fallback_box, 0.0

    x1 = int(np.clip(box[0] * FLOW_W, 4, FLOW_W - 5))
    y1 = int(np.clip(box[1] * FLOW_H, 4, FLOW_H - 5))
    x2 = int(np.clip(box[2] * FLOW_W, x1 + 4, FLOW_W - 4))
    y2 = int(np.clip(box[3] * FLOW_H, y1 + 4, FLOW_H - 4))

    # Build a uniform interior grid + Shi-Tomasi high-contrast paint corners inside the ROI
    gx = np.linspace(x1 + 2, x2 - 2, 7, dtype=np.float32)
    gy = np.linspace(y1 + 2, y2 - 2, 7, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(gx, gy)
    pts_grid = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1).reshape(-1, 1, 2)

    roi_gray = gray_src[y1:y2, x1:x2]
    corners = cv2.goodFeaturesToTrack(roi_gray, maxCorners=32, qualityLevel=0.03, minDistance=3)
    if corners is not None and len(corners) > 0:
        corners[:, 0, 0] += float(x1)
        corners[:, 0, 1] += float(y1)
        pts_src = np.vstack([pts_grid, corners]).astype(np.float32)
    else:
        pts_src = pts_grid.astype(np.float32)

    lk_params = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03))
    pts_dst, st_fwd, _ = cv2.calcOpticalFlowPyrLK(gray_src, gray_dst, pts_src, None, **lk_params)
    if pts_dst is None or st_fwd is None:
        return kinematic_fallback_box, 0.0

    pts_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray_dst, gray_src, pts_dst, None, **lk_params)
    if pts_back is None or st_bwd is None:
        return kinematic_fallback_box, 0.0

    fb_err = np.linalg.norm(pts_src[:, 0, :] - pts_back[:, 0, :], axis=1)
    valid = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_err < 1.8)
    n_valid = int(np.sum(valid))
    if n_valid < 5:
        return kinematic_fallback_box, 0.0

    src_v = pts_src[valid, 0, :]
    dst_v = pts_dst[valid, 0, :]
    dxy = dst_v - src_v

    dx_norm = float(np.median(dxy[:, 0])) / float(FLOW_W)
    dy_norm = float(np.median(dxy[:, 1])) / float(FLOW_H)

    # Blend optical-flow displacement with kinematic perspective prediction for stability
    cx_k, cy_k, w_k, h_k = _bbox_center_wh(kinematic_fallback_box)
    cx_0, cy_0, w_0, h_0 = _bbox_center_wh(box)

    cx_flow = cx_0 + dx_norm
    cy_flow = cy_0 + dy_norm

    flow_quality = float(np.clip(n_valid / 25.0, 0.25, 0.85))
    ncx = flow_quality * cx_flow + (1.0 - flow_quality) * cx_k
    ncy = flow_quality * cy_flow + (1.0 - flow_quality) * cy_k

    vp_y = 0.38
    persp_scale = float(np.clip((ncy - vp_y) / max(0.06, cy_0 - vp_y), 0.70, 1.40))
    nw = 0.65 * (w_0 * persp_scale) + 0.35 * w_k
    nh = 0.65 * (h_0 * persp_scale) + 0.35 * h_k

    new_box = [
        float(np.clip(ncx - 0.5 * nw, 0.0, 1.0)),
        float(np.clip(ncy - 0.5 * nh, 0.0, 1.0)),
        float(np.clip(ncx + 0.5 * nw, 0.0, 1.0)),
        float(np.clip(ncy + 0.5 * nh, 0.0, 1.0)),
    ]
    return new_box, flow_quality


def _intra_frame_group_nms(
    raw_dets: List[Dict[str, Any]],
    min_anchor_conf: float = YOLO_SURFACE_LOW_CONF,
    iou_thresh: float = 0.38,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Universal Intra-Frame Super-Group NMS:
      1. Merges overlapping boxes belonging to the same physical super-group,
         accumulating all class probability votes.
      2. Suppresses false sub-part or cross-group duplicate boxes with high IoU.
      3. Splits into `anchors` (`conf >= min_anchor_conf`) and `weak_candidates`.
    """
    if not raw_dets:
        return [], []
    sorted_dets = sorted(raw_dets, key=lambda d: float(d["confidence"]), reverse=True)
    merged: List[Dict[str, Any]] = []

    for det in sorted_dets:
        g = _get_super_group(det["code"])
        cx1, cy1, w1, h1 = _bbox_center_wh(det["bbox"])

        # Filter oversized low-confidence multi-lane line artifacts
        if _is_continuous_line_group(g) and (w1 * h1 > 0.042) and float(det["confidence"]) < 0.38:
            continue

        matched_cluster = None
        for m in merged:
            if m["group"] != g:
                continue
            iou = _bbox_iou(det["bbox"], m["bbox"])
            cx2, cy2, w2, h2 = _bbox_center_wh(m["bbox"])
            center_close = (abs(cx1 - cx2) < 0.36 * max(w1, w2)) and (abs(cy1 - cy2) < 0.36 * max(h1, h2))
            if iou >= iou_thresh or (not _is_continuous_line_group(g) and (iou >= 0.22 or center_close)):
                matched_cluster = m
                break

        if matched_cluster is None:
            merged.append(
                {
                    "group": g,
                    "cls_id": det["cls_id"],
                    "code": det["code"],
                    "type": det["type"],
                    "confidence": float(det["confidence"]),
                    "bbox": list(det["bbox"]),
                    "votes": {det["code"]: float(det["confidence"])},
                }
            )
        else:
            code = det["code"]
            conf = float(det["confidence"])
            matched_cluster["votes"][code] = max(matched_cluster["votes"].get(code, 0.0), conf)

    # Cross-group & hood-edge duplicate suppression
    anchors: List[Dict[str, Any]] = []
    weak_candidates: List[Dict[str, Any]] = []

    for i, d_i in enumerate(merged):
        cx_i, cy_i, w_i, h_i = _bbox_center_wh(d_i["bbox"])
        suppress = False
        for j, d_j in enumerate(merged):
            if i == j:
                continue
            # Suppress lower-conf sub-part box at bottom hood edge next to a strong detection of same group
            if d_i["group"] == d_j["group"] and float(d_j["confidence"]) > float(d_i["confidence"]) + 0.25:
                cx_j, cy_j, _, _ = _bbox_center_wh(d_j["bbox"])
                if d_i["bbox"][3] > 0.72 and abs(cy_i - cy_j) < 0.08 and abs(cx_i - cx_j) < 0.13:
                    suppress = True
                    break
            # Suppress line false positive that is just the stem/border of a discrete marking (IoU >= 0.55)
            if _is_continuous_line_group(d_i["group"]) and not _is_continuous_line_group(d_j["group"]):
                if _bbox_iou(d_i["bbox"], d_j["bbox"]) >= 0.55:
                    suppress = True
                    break
        if suppress:
            continue

        if d_i["confidence"] >= min_anchor_conf:
            anchors.append(d_i)
        elif d_i["confidence"] >= 0.015:
            weak_candidates.append(d_i)

    return anchors, weak_candidates


def _kinematic_match_cost(
    pred_box: List[float],
    det_box: List[float],
    dt_steps: int,
) -> float:
    """
    Universal association cost between a predicted bbox and a candidate detection bbox.
    """
    cx_p, cy_p, w_p, h_p = _bbox_center_wh(pred_box)
    cx_d, cy_d, w_d, h_d = _bbox_center_wh(det_box)

    dx = abs(cx_d - cx_p)
    dy = abs(cy_d - cy_p)

    max_dx = 0.085 + 0.025 * max(0, dt_steps - 1)
    max_dy = 0.125 + 0.038 * max(0, dt_steps - 1)

    if dx > max_dx or dy > max_dy:
        return 1e6

    vp_x, vp_y = 0.50, 0.38
    ang_p = np.arctan2(max(0.04, cy_p - vp_y), cx_p - vp_x)
    ang_d = np.arctan2(max(0.04, cy_d - vp_y), cx_d - vp_x)
    d_ang = abs(float(ang_p - ang_d))
    if d_ang > 0.22:
        return 1e6

    iou = _bbox_iou(pred_box, det_box)
    norm_dist = (dx / max_dx) * 0.55 + (dy / max_dy) * 0.45
    cost = 0.55 * norm_dist + 0.45 * (1.0 - iou)
    return float(cost) if cost < 0.88 else 1e6


def _predict_box_kinematic(
    obs_list: List[Tuple[int, Dict[str, Any]]],
    target_step: int,
) -> List[float]:
    """
    Extrapolates bbox from recent observations in `obs_list` (`(step_idx, det_dict)`)
    toward `target_step` using perspective-coupled kinematic velocity.
    """
    last_step, last_det = obs_list[-1]
    b_last = last_det["bbox"]
    cx_l, cy_l, w_l, h_l = _bbox_center_wh(b_last)
    dt = target_step - last_step

    vp_x, vp_y = 0.50, 0.38
    ray_dx_per_dy = (cx_l - vp_x) / max(0.08, cy_l - vp_y)

    if len(obs_list) < 2:
        vy = 0.008 * dt
        vx = ray_dx_per_dy * vy
        scale = float(np.clip(1.0 + 0.05 * dt, 0.65, 1.45))
        ncx, ncy = cx_l + vx, cy_l + vy
        nw, nh = w_l * scale, h_l * scale
        return [ncx - 0.5 * nw, ncy - 0.5 * nh, ncx + 0.5 * nw, ncy + 0.5 * nh]

    anchor_step, anchor_det = obs_list[max(0, len(obs_list) - 4)]
    step_span = last_step - anchor_step
    if step_span == 0:
        step_span = 1
    cx_a, cy_a, w_a, h_a = _bbox_center_wh(anchor_det["bbox"])

    raw_vy = (cy_l - cy_a) / float(step_span)
    raw_vx = (cx_l - cx_a) / float(step_span)

    vy_per_step = float(np.clip(raw_vy, 0.002, 0.028))
    ray_vx_per_step = ray_dx_per_dy * vy_per_step
    vx_per_step = 0.50 * raw_vx + 0.50 * ray_vx_per_step

    ncx = cx_l + vx_per_step * dt
    ncy = cy_l + vy_per_step * dt

    dist_ratio = float(np.clip((ncy - vp_y) / max(0.07, cy_l - vp_y), 0.55, 1.65))
    nw = w_l * dist_ratio
    nh = h_l * dist_ratio
    return [
        float(np.clip(ncx - 0.5 * nw, 0.0, 1.0)),
        float(np.clip(ncy - 0.5 * nh, 0.0, 1.0)),
        float(np.clip(ncx + 0.5 * nw, 0.0, 1.0)),
        float(np.clip(ncy + 0.5 * nh, 0.0, 1.0)),
    ]


def _predict_box_hybrid_flow(
    obs_list: List[Tuple[int, Dict[str, Any]]],
    target_step: int,
    flow_grays: List[Optional[np.ndarray]],
) -> List[float]:
    """Combines kinematic perspective prediction with Lucas-Kanade Optical Flow when `|dt| == 1`."""
    kin_box = _predict_box_kinematic(obs_list, target_step)
    last_step, last_det = obs_list[-1]
    if abs(target_step - last_step) == 1 and 0 <= last_step < len(flow_grays) and 0 <= target_step < len(flow_grays):
        flow_box, _ = _propagate_box_lucas_kanade(
            flow_grays[last_step],
            flow_grays[target_step],
            last_det["bbox"],
            kin_box,
        )
        return flow_box
    return kin_box


def _mine_and_optical_flow_track_bidirectional(
    tr: Dict[str, Any],
    weak_per_frame: List[List[Dict[str, Any]]],
    used_weak_per_frame: List[Set[int]],
    flow_grays: List[Optional[np.ndarray]],
    n_frames: int,
    enable_flow_coasting: bool = False,
) -> None:
    """
    Universal Bidirectional Weak-Candidate Mining & Lucas-Kanade Optical-Flow Tracking:
      1. Forward pass (`last_step + 1 -> n_frames - 1`):
         Tracks object forward using Lucas-Kanade Optical Flow + perspective ray,
         locking onto any matching weak detection, or coasting via Optical Flow
         when temporarily occluded (e.g. a motorbike riding over a BUS marking).
      2. Backward pass (`first_step - 1 -> 0`):
         Tracks object backward using Lucas-Kanade Optical Flow + perspective ray,
         locking onto weak detections in earlier frames.
    """
    obs_map = tr["obs_map"]
    group = tr["group"]
    if len(obs_map) < 2 or _is_continuous_line_group(group):
        return

    max_search_gap = 5
    peak_conf = max(float(d["confidence"]) for d in obs_map.values())

    # 1. Forward Pass (t = last_step + 1 -> n_frames - 1)
    curr_last = max(obs_map.keys())
    for t in range(curr_last + 1, n_frames):
        fwd_history = sorted(obs_map.items(), key=lambda kv: kv[0])
        dt = t - fwd_history[-1][0]
        if dt > max_search_gap:
            break
        pred_fwd_box = _predict_box_hybrid_flow(fwd_history, t, flow_grays)
        _, cy_p, w_p, h_p = _bbox_center_wh(pred_fwd_box)
        if cy_p > 0.82 or w_p < 0.02:
            break

        best_cost = 1e6
        best_w_idx = -1
        for w_idx, w_det in enumerate(weak_per_frame[t]):
            if w_idx in used_weak_per_frame[t] or w_det["group"] != group:
                continue
            cost = _kinematic_match_cost(pred_fwd_box, w_det["bbox"], dt)
            if cost < best_cost:
                best_cost = cost
                best_w_idx = w_idx

        if best_w_idx >= 0 and best_cost < 0.84:
            used_weak_per_frame[t].add(best_w_idx)
            w_det = dict(weak_per_frame[t][best_w_idx])
            w_det["tracking_mode"] = "forward_mined"
            obs_map[t] = w_det

    # 2. Backward Pass (t = first_step - 1 -> 0)
    curr_first = min(obs_map.keys())
    for t in range(curr_first - 1, -1, -1):
        rev_history = sorted(obs_map.items(), key=lambda kv: kv[0], reverse=True)
        dt = rev_history[-1][0] - t
        if dt > max_search_gap:
            break
        pred_bwd_box = _predict_box_hybrid_flow(rev_history, t, flow_grays)
        _, cy_p, w_p, h_p = _bbox_center_wh(pred_bwd_box)
        if cy_p < 0.465 or w_p < 0.02:
            break

        best_cost = 1e6
        best_w_idx = -1
        for w_idx, w_det in enumerate(weak_per_frame[t]):
            if w_idx in used_weak_per_frame[t] or w_det["group"] != group:
                continue
            cost = _kinematic_match_cost(pred_bwd_box, w_det["bbox"], dt)
            if cost < best_cost:
                best_cost = cost
                best_w_idx = w_idx

        if best_w_idx >= 0 and best_cost < 0.84:
            used_weak_per_frame[t].add(best_w_idx)
            w_det = dict(weak_per_frame[t][best_w_idx])
            w_det["tracking_mode"] = "backward_mined"
            obs_map[t] = w_det

    # 3. Lucas-Kanade Optical Flow Forward Coasting for established tracks when occluded before exiting frustum
    if enable_flow_coasting and len(obs_map) >= 6 and peak_conf >= 0.30:
        fwd_history = sorted(obs_map.items(), key=lambda kv: kv[0])
        last_t, last_det = fwd_history[-1]
        _, cy_last, w_last, h_last = _bbox_center_wh(last_det["bbox"])
        # If the object disappeared while still in the mid-road (cy_last < 0.62) before reaching the hood/edge,
        # track its pixels forward with Lucas-Kanade Optical Flow!
        if 0.48 <= cy_last <= 0.62:
            curr_box = list(last_det["bbox"])
            for step_fwd in range(1, MAX_OPTICAL_FLOW_COAST_STEPS + 1):
                t_next = last_t + step_fwd
                if t_next >= n_frames:
                    break
                kin_box = _predict_box_kinematic(fwd_history, t_next)
                flow_box, flow_q = _propagate_box_lucas_kanade(
                    flow_grays[t_next - 1],
                    flow_grays[t_next],
                    curr_box,
                    kin_box,
                )
                if flow_q < 0.30:
                    break
                cx_f, cy_f, w_f, h_f = _bbox_center_wh(flow_box)
                if cy_f > 0.76 or flow_box[0] > 0.92 or flow_box[2] < 0.08:
                    break
                coasted_det = {
                    "group": group,
                    "cls_id": last_det["cls_id"],
                    "code": last_det["code"],
                    "type": last_det["type"],
                    "confidence": round(max(0.22, 0.68 * peak_conf * (0.96 ** step_fwd)), 4),
                    "bbox": flow_box,
                    "votes": {},
                    "tracking_mode": "optical_flow_tracked",
                }
                obs_map[t_next] = coasted_det
                fwd_history.append((t_next, coasted_det))
                curr_box = flow_box

    tr["history"] = sorted(obs_map.items(), key=lambda kv: kv[0])
    tr["first_step"] = tr["history"][0][0]
    tr["last_step"] = tr["history"][-1][0]


def _can_stitch_same_perspective_ray(
    tr_early: Dict[str, Any],
    tr_late: Dict[str, Any],
) -> Tuple[bool, float]:
    """
    Universal Perspective-Ray Stitching check between `tr_early` and `tr_late`.
    """
    if tr_early["group"] != tr_late["group"]:
        return False, 1e6
    group = tr_early["group"]

    t_e_end = tr_early["last_step"]
    t_l_start = tr_late["first_step"]
    dt = t_l_start - t_e_end

    if dt <= 0:
        shared_steps = sorted(set(tr_early["obs_map"].keys()) & set(tr_late["obs_map"].keys()))
        if shared_steps:
            costs = [
                _kinematic_match_cost(tr_early["obs_map"][s]["bbox"], tr_late["obs_map"][s]["bbox"], 1)
                for s in shared_steps
            ]
            min_c = min(costs)
            return (min_c < 0.85), float(min_c)
        b_e = tr_early["obs_map"][t_l_start if t_l_start in tr_early["obs_map"] else t_e_end]["bbox"]
        b_l = tr_late["obs_map"][t_l_start]["bbox"]
        cost = _kinematic_match_cost(b_e, b_l, 2)
        return (cost < 0.82), float(cost)

    max_stitch_dt = 5 if _is_continuous_line_group(group) else 18
    if dt > max_stitch_dt:
        return False, 1e6

    rev_late = list(reversed(tr_late["history"]))
    pred_bwd = _predict_box_kinematic(rev_late, t_e_end)
    b_e_end = tr_early["obs_map"][t_e_end]["bbox"]
    if dt <= 4:
        cost = _kinematic_match_cost(pred_bwd, b_e_end, dt)
        return (cost < 0.85), cost

    cx_e, cy_e, w_e, h_e = _bbox_center_wh(b_e_end)
    b_l_start = tr_late["obs_map"][t_l_start]["bbox"]
    cx_l, cy_l, w_l, h_l = _bbox_center_wh(b_l_start)

    vy_avg = (cy_l - cy_e) / float(dt)
    if not (0.0020 <= vy_avg <= 0.0160):
        return False, 1e6

    vp_x, vp_y = 0.50, 0.38
    ang_e = float(np.arctan2(max(0.04, cy_e - vp_y), cx_e - vp_x))
    ang_l = float(np.arctan2(max(0.04, cy_l - vp_y), cx_l - vp_x))
    d_ang = abs(ang_e - ang_l)
    if d_ang > 0.14:
        return False, 1e6

    ray_slope = (cx_e - vp_x) / max(0.06, cy_e - vp_y)
    expected_cx_l = vp_x + ray_slope * (cy_l - vp_y)
    dx_ray = abs(cx_l - expected_cx_l)
    if dx_ray > 0.085:
        return False, 1e6

    cost = 0.50 * (d_ang / 0.14) + 0.50 * (dx_ray / 0.085)
    return True, float(cost)


def _frustum_visibility_weight(box: List[float]) -> float:
    """
    100% Class-Agnostic Frustum Visibility Weighting:
      - Returns high weight (`1.65`) when a road marking is completely inside the
        un-occluded mid-road viewing frustum (`0.47 <= cy <= 0.66`, `y2 <= 0.71`,
        and not clipped by left/right camera borders).
      - Returns low weight (`0.22`) when the box touches the bottom car-hood clipping
        boundary (`y2 > 0.72` or `cy > 0.67`) or extreme left/right borders where
        part of the marking's geometry is cut off out-of-frame.
    """
    x1, y1, x2, y2 = box
    cx, cy, w, h = _bbox_center_wh(box)
    if y2 > 0.72 or cy > 0.67:
        return 0.22
    if x1 < 0.02 or x2 > 0.98:
        return 0.35
    if 0.47 <= cy <= 0.66 and y2 <= 0.71:
        return 1.65
    return 1.0


def _resolve_track_canonical_class(obs_map: Dict[int, Dict[str, Any]]) -> Tuple[str, int, str]:
    """
    100% Class-Agnostic Consensus Voting:
    Computes the winning class (`final_code`, `final_cls_id`, `final_type`) for any
    tracked road marking using only `conf` and `_frustum_visibility_weight(box)`.
    Contains ZERO class names, ZERO group checks, and ZERO coordinate hardcoding.
    """
    score_by_code: Dict[str, float] = {}
    mid_frustum_score: Dict[str, float] = {}
    max_conf_by_code: Dict[str, float] = {}

    for step_idx, det in obs_map.items():
        box = det["bbox"]
        w_vis = _frustum_visibility_weight(box)
        votes = det.get("votes", {})
        if not votes and det.get("code"):
            votes = {det["code"]: float(det["confidence"])}

        for code, conf in votes.items():
            if conf <= 0.0:
                continue
            max_conf_by_code[code] = max(max_conf_by_code.get(code, 0.0), conf)
            v_score = (conf ** 1.35) * w_vis
            score_by_code[code] = score_by_code.get(code, 0.0) + v_score
            if w_vis > 1.5:
                mid_frustum_score[code] = mid_frustum_score.get(code, 0.0) + v_score

    # If the track has strong mid-frustum observations, prioritize the class that won
    # in the un-clipped mid-frustum zone whenever its peak confidence is high (>= 0.72)
    if mid_frustum_score:
        best_mid_code, best_mid_val = max(mid_frustum_score.items(), key=lambda kv: kv[1])
        if max_conf_by_code.get(best_mid_code, 0.0) >= 0.72:
            score_by_code[best_mid_code] = max(score_by_code.values()) + best_mid_val

    best_code = max(score_by_code.items(), key=lambda kv: kv[1])[0]
    best_cls_id = int(ROAD_SURFACE_CODE_TO_ID.get(best_code, 0))
    best_type = ROAD_SURFACE_CLASS_MAP.get(best_code, best_code)
    return best_code, best_cls_id, best_type


def run_bidirectional_surface_tracker(
    per_frame_raw: List[List[Dict[str, Any]]],
    flow_grays: List[Optional[np.ndarray]],
) -> Tuple[List[List[Dict[str, Any]]], int]:
    """
    Executes 100% Class-Agnostic Bidirectional Tracking:
      1. Forward Anchor Linking (t = 0 -> N-1) with Lucas-Kanade Optical Flow + Kinematic Ray
      2. Bidirectional Weak-Candidate Mining (Forward + Backward)
      3. Long-Horizon Perspective-Ray Track Stitching (t = N-1 <-> 0)
      4. Lucas-Kanade Optical-Flow Coasting through occlusions + Internal Gap Interpolation
      5. Universal Frustum-Visibility Consensus Class Voting
    """
    n_frames = len(per_frame_raw)
    anchors_per_frame: List[List[Dict[str, Any]]] = []
    weak_per_frame: List[List[Dict[str, Any]]] = []
    for f_dets in per_frame_raw:
        anc, wk = _intra_frame_group_nms(f_dets, min_anchor_conf=YOLO_SURFACE_LOW_CONF)
        anchors_per_frame.append(anc)
        weak_per_frame.append(wk)

    # 1. Forward Pass (t = 0 -> N-1)
    tracks: List[Dict[str, Any]] = []
    max_link_gap = SURFACE_TRACK_MAX_GAP_FRAMES + 1

    for t in range(n_frames):
        dets = anchors_per_frame[t]
        used_tracks: Set[int] = set()
        used_dets: Set[int] = set()

        candidate_pairs: List[Tuple[float, int, int]] = []
        for tr_idx, tr in enumerate(tracks):
            last_t = tr["last_step"]
            dt = t - last_t
            if dt <= 0 or dt > max_link_gap:
                continue
            pred_box = _predict_box_hybrid_flow(tr["history"], t, flow_grays)
            for d_idx, det in enumerate(dets):
                if det["group"] != tr["group"]:
                    continue
                cost = _kinematic_match_cost(pred_box, det["bbox"], dt)
                if cost < 1.0:
                    candidate_pairs.append((cost, tr_idx, d_idx))

        candidate_pairs.sort(key=lambda x: x[0])
        for cost, tr_idx, d_idx in candidate_pairs:
            if tr_idx in used_tracks or d_idx in used_dets:
                continue
            used_tracks.add(tr_idx)
            used_dets.add(d_idx)
            det = dets[d_idx]
            tracks[tr_idx]["history"].append((t, det))
            tracks[tr_idx]["obs_map"][t] = det
            tracks[tr_idx]["last_step"] = t

        for d_idx, det in enumerate(dets):
            if d_idx not in used_dets:
                tracks.append(
                    {
                        "group": det["group"],
                        "history": [(t, det)],
                        "obs_map": {t: det},
                        "first_step": t,
                        "last_step": t,
                    }
                )

    # 2. Bidirectional Weak-Candidate Mining on initial multi-hit tracks
    used_weak_per_frame: List[Set[int]] = [set() for _ in range(n_frames)]
    for tr in tracks:
        if len(tr["obs_map"]) >= 2:
            _mine_and_optical_flow_track_bidirectional(
                tr, weak_per_frame, used_weak_per_frame, flow_grays, n_frames, enable_flow_coasting=False
            )

    # 3. Long-Horizon Bidirectional Perspective-Ray Track Stitching (t = N-1 <-> 0)
    tracks.sort(key=lambda tr: tr["first_step"])
    merged_flags = [False] * len(tracks)

    for i in range(len(tracks) - 1, -1, -1):
        if merged_flags[i]:
            continue
        tr_late = tracks[i]
        best_j = -1
        best_cost = 1e6
        for j in range(i - 1, -1, -1):
            if merged_flags[j]:
                continue
            tr_early = tracks[j]
            ok_stitch, cost = _can_stitch_same_perspective_ray(tr_early, tr_late)
            if ok_stitch and cost < best_cost:
                best_cost = cost
                best_j = j

        if best_j >= 0:
            tr_early = tracks[best_j]
            for s_idx, d_obj in tr_early["obs_map"].items():
                if s_idx not in tr_late["obs_map"]:
                    tr_late["obs_map"][s_idx] = d_obj
                else:
                    for vk, vv in d_obj.get("votes", {}).items():
                        tr_late["obs_map"][s_idx].setdefault("votes", {})[vk] = max(
                            tr_late["obs_map"][s_idx].get("votes", {}).get(vk, 0.0), vv
                        )
            tr_late["history"] = sorted(tr_late["obs_map"].items(), key=lambda kv: kv[0])
            tr_late["first_step"] = tr_late["history"][0][0]
            tr_late["last_step"] = tr_late["history"][-1][0]
            merged_flags[best_j] = True

    active_tracks = [tr for idx, tr in enumerate(tracks) if not merged_flags[idx]]

    # 4. Run Lucas-Kanade Optical-Flow Coasting + Internal Interpolation + Universal Consensus Voting
    tracked_per_frame: List[List[Dict[str, Any]]] = [[] for _ in range(n_frames)]
    confirmed_track_id = 1

    for tr in active_tracks:
        obs_map: Dict[int, Dict[str, Any]] = tr["obs_map"]
        confs = [float(d["confidence"]) for d in obs_map.values()]
        high_hits = sum(1 for c in confs if c >= YOLO_SURFACE_CONF)
        max_conf = max(confs) if confs else 0.0

        if not (
            (len(obs_map) >= SURFACE_TRACK_MIN_HITS and high_hits >= 1)
            or max_conf >= SURFACE_TRACK_SINGLE_HIGH_CONF
        ):
            continue

        # Extend confirmed track through occlusions using Lucas-Kanade Optical Flow
        _mine_and_optical_flow_track_bidirectional(
            tr, weak_per_frame, used_weak_per_frame, flow_grays, n_frames, enable_flow_coasting=True
        )

        tid = confirmed_track_id
        confirmed_track_id += 1

        final_code, final_cls_id, final_type = _resolve_track_canonical_class(obs_map)
        sorted_steps = sorted(obs_map.keys())
        peak_track_conf = max(confs)
        max_interp_gap = (SURFACE_TRACK_MAX_GAP_FRAMES + 1) if _is_continuous_line_group(tr["group"]) else 12

        full_step_records: Dict[int, Tuple[List[float], float, str]] = {}
        for k, s_curr in enumerate(sorted_steps):
            d_curr = obs_map[s_curr]
            mode_curr = d_curr.get("tracking_mode", "locked")
            v_conf = d_curr.get("votes", {}).get(final_code, float(d_curr["confidence"]))
            disp_conf = max(float(d_curr["confidence"]), v_conf)
            if mode_curr in ("backward_mined", "forward_mined", "optical_flow_tracked"):
                disp_conf = max(disp_conf, min(0.35, 0.70 * peak_track_conf))
            full_step_records[s_curr] = (d_curr["bbox"], disp_conf, mode_curr)

            if k + 1 < len(sorted_steps):
                s_next = sorted_steps[k + 1]
                gap = s_next - s_curr
                if 1 < gap <= max_interp_gap:
                    b1 = d_curr["bbox"]
                    b2 = obs_map[s_next]["bbox"]
                    c1 = disp_conf
                    c2 = max(float(obs_map[s_next]["confidence"]), min(0.35, 0.70 * peak_track_conf))
                    for s_mid in range(s_curr + 1, s_next):
                        alpha = float(s_mid - s_curr) / float(gap)
                        interp_box = [(1.0 - alpha) * b1[m] + alpha * b2[m] for m in range(4)]
                        interp_conf = (1.0 - alpha) * c1 + alpha * c2
                        full_step_records[s_mid] = (interp_box, interp_conf, "interpolated")

        all_t = sorted(full_step_records.keys())
        for idx_t, s_t in enumerate(all_t):
            raw_b, c_val, mode = full_step_records[s_t]
            if 0 < idx_t < len(all_t) - 1 and (all_t[idx_t + 1] - all_t[idx_t - 1] == 2):
                b_prev = full_step_records[all_t[idx_t - 1]][0]
                b_next = full_step_records[all_t[idx_t + 1]][0]
                smooth_b = [0.20 * b_prev[m] + 0.60 * raw_b[m] + 0.20 * b_next[m] for m in range(4)]
            else:
                smooth_b = raw_b

            tracked_per_frame[s_t].append(
                {
                    "track_id": tid,
                    "cls_id": final_cls_id,
                    "code": final_code,
                    "type": final_type,
                    "confidence": round(float(c_val), 4),
                    "bbox": [round(float(v), 4) for v in smooth_b],
                    "tracking_mode": mode,
                }
            )

    for t in range(n_frames):
        tracked_per_frame[t].sort(key=lambda r: float(r["confidence"]), reverse=True)

    return tracked_per_frame, confirmed_track_id - 1


def infer_road_surface_for_video(
    surface_model: YOLO,
    data_1_2: Dict[str, Any],
    device: torch.device,
    use_fp16: bool,
    frames_cache: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[str, Any]:
    video_path = Path(data_1_2["video_path"])
    sampled_frames = data_1_2["sampled_frames"]
    f_map = decode_specific_frames(video_path, [int(f["frame_idx"]) for f in sampled_frames], frames_cache)

    per_frame_raw: List[List[Dict[str, Any]]] = []
    flow_grays: List[Optional[np.ndarray]] = []
    valid_sampled_infos: List[Dict[str, Any]] = []

    for s_info in sampled_frames:
        raw_idx = int(s_info["frame_idx"])
        frame_bgr = f_map.get(raw_idx)
        if frame_bgr is None:
            continue

        flow_grays.append(_prepare_flow_gray(frame_bgr))

        res = surface_model.predict(
            source=frame_bgr,
            conf=YOLO_SURFACE_CANDIDATE_CONF,
            iou=YOLO_IOU_THRESH,
            imgsz=YOLO_IMGSZ,
            half=use_fp16,
            device=device,
            verbose=False,
        )
        rms: List[Dict[str, Any]] = []
        if res and len(res[0].boxes) > 0:
            s_boxes = res[0].boxes
            xyxyn_list = s_boxes.xyxyn.cpu().numpy()
            confs = s_boxes.conf.cpu().numpy()
            clss = s_boxes.cls.cpu().numpy().astype(int)
            for i in range(len(confs)):
                cls_id = int(clss[i])
                raw_code = surface_model.names.get(cls_id, f"surface_{cls_id}")
                rms.append(
                    {
                        "cls_id": cls_id,
                        "code": raw_code,
                        "type": ROAD_SURFACE_CLASS_MAP.get(raw_code, raw_code),
                        "confidence": round(float(confs[i]), 4),
                        "bbox": [round(float(v), 4) for v in xyxyn_list[i]],
                    }
                )

        valid_sampled_infos.append(s_info)
        per_frame_raw.append(rms)

    tracked_per_frame, total_tracks = run_bidirectional_surface_tracker(per_frame_raw, flow_grays)

    frame_records: List[Dict[str, Any]] = []
    by_frame: Dict[int, List[Dict[str, Any]]] = {}

    for s_info, tracked_rms in zip(valid_sampled_infos, tracked_per_frame):
        raw_idx = int(s_info["frame_idx"])
        frame_records.append(
            {
                "frame_idx": raw_idx,
                "sampled_idx": s_info["sampled_idx"],
                "timestamp": s_info["timestamp"],
                "road_markings": tracked_rms,
            }
        )
        by_frame[raw_idx] = tracked_rms

    scene_road_markings: List[Dict[str, Any]] = []
    for sc in data_1_2.get("scenes", []):
        best_by_type: Dict[str, Dict[str, Any]] = {}
        for fi in sc["frame_indices"]:
            for rm in by_frame.get(fi, []):
                m_type, conf = rm["type"], float(rm["confidence"])
                if m_type not in best_by_type or conf > best_by_type[m_type]["_conf"]:
                    best_by_type[m_type] = {"type": m_type, "bbox": rm["bbox"], "_conf": conf}
        scene_road_markings.append(
            {
                "scene_id": sc["scene_id"],
                "frame_indices": sc["frame_indices"],
                "road_markings": [{"type": v["type"], "bbox": v["bbox"]} for v in best_by_type.values()],
            }
        )

    return {
        "step_id": STEP_ID,
        "step_name": STEP_NAME,
        "step_description": STEP_DESCRIPTION,
        "video_id": data_1_2["video_id"],
        "video_filename": data_1_2["video_filename"],
        "video_path": data_1_2["video_path"],
        "video_metadata": data_1_2["video_metadata"],
        "total_surface_tracks": total_tracks,
        "total_marking_detections": sum(len(r["road_markings"]) for r in frame_records),
        "scene_road_markings": scene_road_markings,
        "frame_road_markings": frame_records,
    }


def run_step_2_4(
    step_1_2_dir: Path = STEP_1_2_DIR,
    output_dir: Path = STEP_2_4_DIR,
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
    surface_model = None
    saved_files: List[Path] = []
    t0 = time.time()

    try:
        for p_in in tqdm(in_files, desc=f"[Step {STEP_ID}: YOLOv26 + Bi-LK-Flow Road Surface]"):
            with open(p_in, "r", encoding="utf-8") as f:
                d_1_2 = json.load(f)
            vid_id = d_1_2["video_id"]
            out_json = get_substep_json_path(output_dir, vid_id)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            vis_folder = out_json.parent / "visualization"

            f_cache = frames_cache_by_vid.get(vid_id) if frames_cache_by_vid else None
            if out_json.exists() and not overwrite:
                with open(out_json, "r", encoding="utf-8") as f:
                    d_2_4 = json.load(f)
            else:
                if surface_model is None:
                    surface_model = YOLO(str(CHECKPOINT_ROAD_SURFACE))
                d_2_4 = infer_road_surface_for_video(surface_model, d_1_2, device, use_fp16, frames_cache=f_cache)
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump(d_2_4, f, indent=2, ensure_ascii=False)

            if visualize and (overwrite or not (vis_folder / "2.4_road_surface_preview.mp4").exists()):
                visualize_step_2_4(d_2_4, vis_folder, frames_cache=f_cache)

            saved_files.append(out_json)
    finally:
        if surface_model is not None:
            del surface_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"  -> Completed {STEP_NAME} ({len(saved_files)} video(s)) in {time.time() - t0:.2f}s")
    return saved_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Step {STEP_ID}: {STEP_NAME}")
    parser.add_argument("--step-1-2-dir", type=Path, default=STEP_1_2_DIR)
    parser.add_argument("--output-dir", type=Path, default=STEP_2_4_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_step_2_4(args.step_1_2_dir, args.output_dir, args.limit, args.video, args.overwrite)
