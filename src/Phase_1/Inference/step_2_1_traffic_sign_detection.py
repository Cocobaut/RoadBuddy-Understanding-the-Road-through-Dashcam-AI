"""
RoadBuddy AI - Phase 1 Inference: Sub-Step 2.1 (2.1_traffic_sign_detection)
===========================================================================
Branch 1A: Runs YOLOv26l Traffic Sign Detection + ByteTrack + Bidirectional
Kinematic & Perspective-Ray Track Stitching + Internal Trajectory Interpolation
+ Unmatched HSV Sign ROI Candidate Proposer across sampled frames.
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
    CANDIDATE_SIGN_TRACK_ID_OFFSET,
    CHECKPOINT_TRAFFIC_SIGN,
    ENABLE_HSV_SIGN_FALLBACK_PROPOSER,
    STEP_1_2_DIR,
    STEP_2_1_DIR,
    TRACKER_CONFIG,
    YOLO_IMGSZ,
    YOLO_IOU_THRESH,
    YOLO_SIGN_CONF,
    YOLO_SIGN_CONFIDENT_THRESH,
    YOLO_SIGN_SINGLE_FRAME_CONF_THRESH,
    ensure_output_directories,
    get_substep_json_path,
)
from models import extract_clean_sign_code, map_sign_code_to_semantic_class
from visualizer import decode_specific_frames, visualize_step_2_1

STEP_ID = "2.1"
STEP_NAME = "2.1_traffic_sign_detection"
STEP_DESCRIPTION = (
    "Nhánh 1A: Nhận diện & Theo vết hai chiều (YOLOv26l + ByteTrack + Bidirectional Trajectory Stitching) biển báo giao thông"
)


def compute_iou_px(box_a: List[int], box_b: List[int]) -> float:
    xa, ya = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    xb, yb = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter <= 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return float(inter) / float(area_a + area_b - inter + 1e-6)


def _bbox_norm_center_wh(box_n: List[float]) -> Tuple[float, float, float, float]:
    w = max(1e-4, float(box_n[2]) - float(box_n[0]))
    h = max(1e-4, float(box_n[3]) - float(box_n[1]))
    cx = 0.5 * (float(box_n[0]) + float(box_n[2]))
    cy = 0.5 * (float(box_n[1]) + float(box_n[3]))
    return cx, cy, w, h


def _predict_sign_box_norm(apps: List[Dict[str, Any]], target_s_idx: int) -> List[float]:
    """
    Extrapolates normalized sign bbox toward `target_s_idx` (forward if target > last,
    backward if target < first) using kinematic center & scale velocity.
    """
    if target_s_idx >= int(apps[-1]["sampled_idx"]):
        ref_app = apps[-1]
        dt = target_s_idx - int(ref_app["sampled_idx"])
        if len(apps) >= 2:
            anchor_app = apps[max(0, len(apps) - 4)]
            span = max(1, int(ref_app["sampled_idx"]) - int(anchor_app["sampled_idx"]))
            cx1, cy1, w1, h1 = _bbox_norm_center_wh(anchor_app["bbox_normalized"])
            cx2, cy2, w2, h2 = _bbox_norm_center_wh(ref_app["bbox_normalized"])
            vx = float(np.clip((cx2 - cx1) / span, -0.045, 0.045))
            vy = float(np.clip((cy2 - cy1) / span, -0.035, 0.035))
            vw = float(np.clip((w2 - w1) / span, -0.008, 0.012))
            vh = float(np.clip((h2 - h1) / span, -0.008, 0.012))
        else:
            cx2, cy2, w2, h2 = _bbox_norm_center_wh(ref_app["bbox_normalized"])
            vx = 0.006 * np.sign(cx2 - 0.50)
            vy = -0.002
            vw, vh = 0.001, 0.001
        ncx = cx2 + vx * dt
        ncy = cy2 + vy * dt
        nw = max(0.006, w2 + vw * dt)
        nh = max(0.008, h2 + vh * dt)
    else:
        ref_app = apps[0]
        dt = target_s_idx - int(ref_app["sampled_idx"])  # negative
        if len(apps) >= 2:
            anchor_app = apps[min(len(apps) - 1, 3)]
            span = max(1, int(anchor_app["sampled_idx"]) - int(ref_app["sampled_idx"]))
            cx1, cy1, w1, h1 = _bbox_norm_center_wh(ref_app["bbox_normalized"])
            cx2, cy2, w2, h2 = _bbox_norm_center_wh(anchor_app["bbox_normalized"])
            vx = float(np.clip((cx2 - cx1) / span, -0.045, 0.045))
            vy = float(np.clip((cy2 - cy1) / span, -0.035, 0.035))
            vw = float(np.clip((w2 - w1) / span, -0.008, 0.012))
            vh = float(np.clip((h2 - h1) / span, -0.008, 0.012))
        else:
            cx1, cy1, w1, h1 = _bbox_norm_center_wh(ref_app["bbox_normalized"])
            vx = 0.006 * np.sign(cx1 - 0.50)
            vy = -0.002
            vw, vh = 0.001, 0.001
        ncx = cx1 + vx * dt
        ncy = cy1 + vy * dt
        nw = max(0.006, w1 + vw * dt)
        nh = max(0.008, h1 + vh * dt)

    return [
        float(np.clip(ncx - 0.5 * nw, 0.0, 1.0)),
        float(np.clip(ncy - 0.5 * nh, 0.0, 1.0)),
        float(np.clip(ncx + 0.5 * nw, 0.0, 1.0)),
        float(np.clip(ncy + 0.5 * nh, 0.0, 1.0)),
    ]


def _can_stitch_sign_tracklets(tr_early: Dict[str, Any], tr_late: Dict[str, Any]) -> Tuple[bool, float]:
    """
    Determines whether `tr_early` and `tr_late` belong to the same physical traffic sign
    across a gap (e.g. when a small far-field sign is intermittently detected or a near-field
    sign moves faster than 1 box-width per sampled frame so ByteTrack loses IoU overlap).
    """
    apps_e = tr_early["appearances"]
    apps_l = tr_late["appearances"]
    if not apps_e or not apps_l:
        return False, 1e6

    s_e_end = int(apps_e[-1]["sampled_idx"])
    s_l_start = int(apps_l[0]["sampled_idx"])
    dt = s_l_start - s_e_end
    if dt <= 0 or dt > 14:
        return False, 1e6

    code_e = extract_clean_sign_code(tr_early["yolo_code"])
    code_l = extract_clean_sign_code(tr_late["yolo_code"])
    if code_e == "CANDIDATE_SIGN" or code_l == "CANDIDATE_SIGN":
        return False, 1e6

    # On poles with multiple stacked signs (e.g. P.130 above P.131a), require code agreement
    # whenever both tracklets have confident QCVN codes.
    if code_e != code_l:
        max_c_e = max(float(a["confidence"]) for a in apps_e)
        max_c_l = max(float(a["confidence"]) for a in apps_l)
        if max_c_e >= 0.45 and max_c_l >= 0.45:
            return False, 1e6

    box_e = apps_e[-1]["bbox_normalized"]
    box_l = apps_l[0]["bbox_normalized"]
    cx_e, cy_e, w_e, h_e = _bbox_norm_center_wh(box_e)
    cx_l, cy_l, w_l, h_l = _bbox_norm_center_wh(box_l)

    # Compare both forward prediction from tr_early and backward prediction from tr_late
    pred_fwd = _predict_sign_box_norm(apps_e, s_l_start)
    pred_bwd = _predict_sign_box_norm(apps_l, s_e_end)
    cx_pf, cy_pf, _, _ = _bbox_norm_center_wh(pred_fwd)
    cx_pb, cy_pb, _, _ = _bbox_norm_center_wh(pred_bwd)

    err_fwd = np.hypot(cx_l - cx_pf, cy_l - cy_pf)
    err_bwd = np.hypot(cx_e - cx_pb, cy_e - cy_pb)
    err_raw = np.hypot(cx_l - cx_e, cy_l - cy_e)
    best_err = min(float(err_fwd), float(err_bwd), float(err_raw))

    max_allowed_err = 0.045 + 0.012 * min(8, dt)
    if best_err > max_allowed_err:
        return False, 1e6

    # Sign size should not shrink drastically as the vehicle drives forward
    if (w_l * h_l) < 0.45 * (w_e * h_e):
        return False, 1e6

    cost = best_err / max_allowed_err
    if code_e == code_l:
        cost *= 0.65
    return True, float(cost)


def _stitch_and_interpolate_sign_tracks(
    tracks_summary: Dict[int, Dict[str, Any]],
    sampled_frames: List[Dict[str, Any]],
    w_orig: int,
    h_orig: int,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, List[Dict[str, Any]]]]:
    """
    Executes Bidirectional Sign Track Stitching & Internal Gap Interpolation:
      1. Merges fragmented YOLO sign tracklets (both forward and backward) that belong
         to the same physical sign on a pole.
      2. Interpolates missing internal sampled frames (`gap <= 10` sampled frames)
         so confirmed signs never blink out in intermediate scenes.
      3. Reassigns a canonical `yolo_code` and `class` to every appearance in each track
         by confidence-weighted consensus voting.
    """
    sampled_meta_by_sidx: Dict[int, Dict[str, Any]] = {
        int(s["sampled_idx"]): s for s in sampled_frames
    }

    yolo_tids = [
        tid for tid, tr in tracks_summary.items()
        if int(tid) < CANDIDATE_SIGN_TRACK_ID_OFFSET and tr.get("yolo_code") != "CANDIDATE_SIGN"
    ]
    cand_tids = [tid for tid in tracks_summary.keys() if tid not in set(yolo_tids)]

    yolo_tracks = [tracks_summary[tid] for tid in yolo_tids]
    for tr in yolo_tracks:
        tr["appearances"].sort(key=lambda a: int(a["sampled_idx"]))

    yolo_tracks.sort(key=lambda tr: int(tr["appearances"][0]["sampled_idx"]) if tr["appearances"] else 0)

    # Iteratively stitch tracklets until no further valid merges remain
    changed = True
    while changed:
        changed = False
        n_tr = len(yolo_tracks)
        best_pair = None
        best_cost = 1e6
        for i in range(n_tr):
            for j in range(i + 1, n_tr):
                tr_a, tr_b = yolo_tracks[i], yolo_tracks[j]
                if int(tr_a["appearances"][0]["sampled_idx"]) <= int(tr_b["appearances"][0]["sampled_idx"]):
                    tr_early, tr_late, idx_e, idx_l = tr_a, tr_b, i, j
                else:
                    tr_early, tr_late, idx_e, idx_l = tr_b, tr_a, j, i
                ok, cost = _can_stitch_sign_tracklets(tr_early, tr_late)
                if ok and cost < best_cost:
                    best_cost = cost
                    best_pair = (idx_e, idx_l)

        if best_pair is not None:
            idx_e, idx_l = best_pair
            tr_early = yolo_tracks[idx_e]
            tr_late = yolo_tracks[idx_l]
            # Keep the smaller non-fallback track_id (< 1000) as canonical ID if available
            tid_e, tid_l = int(tr_early["track_id"]), int(tr_late["track_id"])
            if (tid_l < 1000 <= tid_e) or (len(tr_late["appearances"]) > len(tr_early["appearances"]) and tid_l < 1000):
                keep_tid = tid_l
            else:
                keep_tid = tid_e

            by_sidx: Dict[int, Dict[str, Any]] = {}
            for a in tr_early["appearances"] + tr_late["appearances"]:
                s_i = int(a["sampled_idx"])
                if s_i not in by_sidx or float(a["confidence"]) > float(by_sidx[s_i]["confidence"]):
                    by_sidx[s_i] = a

            merged_apps = [by_sidx[k] for k in sorted(by_sidx.keys())]
            tr_early["track_id"] = keep_tid
            tr_early["appearances"] = merged_apps

            # Consensus vote for canonical sign code
            vote_by_code: Dict[str, float] = {}
            for a in merged_apps:
                vote_by_code[a["yolo_code"]] = vote_by_code.get(a["yolo_code"], 0.0) + (float(a["confidence"]) ** 1.3)
            win_code = max(vote_by_code.items(), key=lambda kv: kv[1])[0]
            tr_early["yolo_code"] = win_code
            tr_early["class"] = map_sign_code_to_semantic_class(win_code, default_type="traffic_sign")

            yolo_tracks.pop(idx_l)
            yolo_tracks.sort(key=lambda tr: int(tr["appearances"][0]["sampled_idx"]) if tr["appearances"] else 0)
            changed = True

    # Finalize stitched tracks and interpolate internal gaps (gap <= 10 sampled frames)
    new_tracks_summary: Dict[int, Dict[str, Any]] = {}
    per_frame_dets: Dict[int, List[Dict[str, Any]]] = {int(s["frame_idx"]): [] for s in sampled_frames}

    for tr in yolo_tracks:
        apps = tr["appearances"]
        if not apps:
            continue
        tid = int(tr["track_id"])
        # Ensure unique tid
        while tid in new_tracks_summary:
            tid += 1
        tr["track_id"] = tid

        vote_by_code: Dict[str, float] = {}
        for a in apps:
            vote_by_code[a["yolo_code"]] = vote_by_code.get(a["yolo_code"], 0.0) + (float(a["confidence"]) ** 1.3)
        win_code = max(vote_by_code.items(), key=lambda kv: kv[1])[0]
        win_class = map_sign_code_to_semantic_class(win_code, default_type="traffic_sign")
        tr["yolo_code"] = win_code
        tr["class"] = win_class

        # Interpolate internal gaps for multi-frame tracks
        full_apps: List[Dict[str, Any]] = []
        for k, a_curr in enumerate(apps):
            a_curr = dict(a_curr)
            a_curr["track_id"] = tid
            a_curr["yolo_code"] = win_code
            a_curr["class"] = win_class
            full_apps.append(a_curr)

            if k + 1 < len(apps):
                a_next = apps[k + 1]
                s_curr = int(a_curr["sampled_idx"])
                s_next = int(a_next["sampled_idx"])
                gap = s_next - s_curr
                if 1 < gap <= 10:
                    b1 = a_curr["bbox_normalized"]
                    b2 = a_next["bbox_normalized"]
                    c1 = float(a_curr["confidence"])
                    c2 = float(a_next["confidence"])
                    for s_mid in range(s_curr + 1, s_next):
                        meta_mid = sampled_meta_by_sidx.get(s_mid)
                        if meta_mid is None:
                            continue
                        alpha = float(s_mid - s_curr) / float(gap)
                        ib_norm = [round((1.0 - alpha) * float(b1[m]) + alpha * float(b2[m]), 4) for m in range(4)]
                        ib_px = [
                            int(round(ib_norm[0] * w_orig)),
                            int(round(ib_norm[1] * h_orig)),
                            int(round(ib_norm[2] * w_orig)),
                            int(round(ib_norm[3] * h_orig)),
                        ]
                        ic = round((1.0 - alpha) * c1 + alpha * c2, 4)
                        full_apps.append(
                            {
                                "track_id": tid,
                                "branch_source": "traffic_sign",
                                "class": win_class,
                                "yolo_code": win_code,
                                "confidence": ic,
                                "frame_idx": int(meta_mid["frame_idx"]),
                                "sampled_idx": s_mid,
                                "timestamp": meta_mid["timestamp"],
                                "bbox_normalized": ib_norm,
                                "bbox_pixel": ib_px,
                            }
                        )

        tr["appearances"] = full_apps
        new_tracks_summary[tid] = tr
        for a in full_apps:
            per_frame_dets.setdefault(int(a["frame_idx"]), []).append(a)

    for c_tid in cand_tids:
        c_tr = tracks_summary[c_tid]
        new_tracks_summary[int(c_tid)] = c_tr
        for a in c_tr["appearances"]:
            per_frame_dets.setdefault(int(a["frame_idx"]), []).append(a)

    return new_tracks_summary, per_frame_dets


def propose_unmatched_sign_candidates(frame_bgr: np.ndarray, existing_boxes_px: List[List[int]]) -> List[List[int]]:
    h_orig, w_orig = frame_bgr.shape[:2]
    scale = 1280.0 / float(max(1, w_orig))
    small_w, small_h = 1280, max(64, int(round(h_orig * scale)))
    small_bgr = cv2.resize(frame_bgr, (small_w, small_h))

    y_min, y_max = int(0.03 * small_h), int(0.68 * small_h)
    roi_hsv = cv2.cvtColor(small_bgr[y_min:y_max, :], cv2.COLOR_BGR2HSV)

    mask_red = cv2.bitwise_or(
        cv2.inRange(roi_hsv, np.array([0, 130, 85]), np.array([9, 255, 255])),
        cv2.inRange(roi_hsv, np.array([170, 130, 85]), np.array([180, 255, 255])),
    )
    mask_blue = cv2.inRange(roi_hsv, np.array([102, 140, 85]), np.array([128, 255, 255]))
    mask_yellow = cv2.inRange(roi_hsv, np.array([18, 150, 105]), np.array([30, 255, 255]))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidates_px: List[List[int]] = []

    for color_mask in (mask_red, mask_blue, mask_yellow):
        closed = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 360 or area > 38000:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 20 or bh < 20 or bw > 220 or bh > 220:
                continue
            aspect = float(bw) / float(max(1, bh))
            if not (0.72 <= aspect <= 1.38):
                continue
            extent = area / float(bw * bh)
            solidity = area / max(1.0, cv2.contourArea(cv2.convexHull(cnt)))
            if extent < 0.50 or solidity < 0.86:
                continue

            cand_box = [
                max(0, int(round(x / scale))),
                max(0, int(round((y + y_min) / scale))),
                min(w_orig, int(round((x + bw) / scale))),
                min(h_orig, int(round((y + y_min + bh) / scale))),
            ]
            if any(compute_iou_px(cand_box, eb) >= 0.20 for eb in existing_boxes_px):
                continue
            if any(compute_iou_px(cand_box, cb) >= 0.35 for cb in candidates_px):
                continue
            candidates_px.append(cand_box)

    return candidates_px[:6]


def infer_traffic_signs_for_video(
    sign_model: YOLO,
    data_1_2: Dict[str, Any],
    device: torch.device,
    use_fp16: bool,
    frames_cache: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[str, Any]:
    if hasattr(sign_model, "predictor") and sign_model.predictor is not None:
        sign_model.predictor = None

    video_path = Path(data_1_2["video_path"])
    sampled_frames = data_1_2["sampled_frames"]
    f_map = decode_specific_frames(video_path, [int(f["frame_idx"]) for f in sampled_frames], frames_cache)

    fallback_sign_tid = 1000
    next_candidate_tid = CANDIDATE_SIGN_TRACK_ID_OFFSET + 1
    active_cand_tracks: Dict[int, Tuple[List[int], int]] = {}
    recent_sign_tracks: Dict[int, Tuple[List[int], int, str]] = {}

    frame_records: List[Dict[str, Any]] = []
    tracks_summary: Dict[int, Dict[str, Any]] = {}
    w_orig = int(data_1_2.get("video_metadata", {}).get("width", 2560))
    h_orig = int(data_1_2.get("video_metadata", {}).get("height", 1440))

    for s_info in sampled_frames:
        raw_idx = int(s_info["frame_idx"])
        cur_s_idx = int(s_info["sampled_idx"])
        frame_bgr = f_map.get(raw_idx)
        if frame_bgr is None:
            continue
        h_orig, w_orig = frame_bgr.shape[:2]

        sign_results = sign_model.track(
            source=frame_bgr,
            persist=True,
            tracker=TRACKER_CONFIG,
            conf=YOLO_SIGN_CONF,
            iou=YOLO_IOU_THRESH,
            imgsz=YOLO_IMGSZ,
            half=use_fp16,
            device=device,
            verbose=False,
        )

        dets_in_frame: List[Dict[str, Any]] = []
        yolo_boxes_px: List[List[int]] = []

        if sign_results and len(sign_results[0].boxes) > 0:
            boxes = sign_results[0].boxes
            xyxyn_list = boxes.xyxyn.cpu().numpy()
            xyxy_list = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

            for i in range(len(confs)):
                bbox_px = [int(round(float(v))) for v in xyxy_list[i]]
                cls_id = int(clss[i])
                yolo_code = sign_model.names.get(cls_id, f"sign_{cls_id}")

                if ids is None:
                    if float(confs[i]) < YOLO_SIGN_CONF:
                        continue
                    reassoc_tid, best_re_score = None, 0.0
                    cx_i = 0.5 * (bbox_px[0] + bbox_px[2]) / float(max(1, w_orig))
                    cy_i = 0.5 * (bbox_px[1] + bbox_px[3]) / float(max(1, h_orig))
                    for r_tid, (r_box, r_s_idx, r_code) in recent_sign_tracks.items():
                        dt_s = cur_s_idx - r_s_idx
                        if 0 < dt_s <= 4:
                            iou_r = compute_iou_px(bbox_px, r_box)
                            cx_r = 0.5 * (r_box[0] + r_box[2]) / float(max(1, w_orig))
                            cy_r = 0.5 * (r_box[1] + r_box[3]) / float(max(1, h_orig))
                            dist_n = float(np.hypot(cx_i - cx_r, cy_i - cy_r))
                            code_match = extract_clean_sign_code(yolo_code) == extract_clean_sign_code(r_code)
                            score_r = iou_r + (0.35 if (code_match and dist_n < 0.065) else 0.0)
                            if score_r >= 0.25 and score_r > best_re_score:
                                best_re_score, reassoc_tid = score_r, r_tid
                    tid = reassoc_tid if reassoc_tid is not None else fallback_sign_tid
                    if reassoc_tid is None:
                        fallback_sign_tid += 1
                else:
                    tid = int(ids[i])

                recent_sign_tracks[tid] = (bbox_px, cur_s_idx, yolo_code)
                sem_class = map_sign_code_to_semantic_class(yolo_code, default_type="traffic_sign")
                bbox_norm = [round(float(v), 4) for v in xyxyn_list[i]]
                conf_val = round(float(confs[i]), 4)
                yolo_boxes_px.append(bbox_px)

                det_entry = {
                    "track_id": tid,
                    "branch_source": "traffic_sign",
                    "class": sem_class,
                    "yolo_code": yolo_code,
                    "confidence": conf_val,
                    "frame_idx": raw_idx,
                    "sampled_idx": cur_s_idx,
                    "timestamp": s_info["timestamp"],
                    "bbox_normalized": bbox_norm,
                    "bbox_pixel": bbox_px,
                }
                dets_in_frame.append(det_entry)
                tr_rec = tracks_summary.setdefault(
                    tid,
                    {"track_id": tid, "branch_source": "traffic_sign", "class": sem_class, "yolo_code": yolo_code, "appearances": []},
                )
                tr_rec["appearances"].append(det_entry)
                best_app = max(tr_rec["appearances"], key=lambda a: a["confidence"])
                tr_rec["yolo_code"] = best_app["yolo_code"]
                tr_rec["class"] = best_app["class"]

        if ENABLE_HSV_SIGN_FALLBACK_PROPOSER:
            for c_box in propose_unmatched_sign_candidates(frame_bgr, yolo_boxes_px):
                matched_tid, best_iou = None, 0.0
                for c_tid, (prev_box, prev_s_idx) in list(active_cand_tracks.items()):
                    if cur_s_idx - prev_s_idx > 6:
                        del active_cand_tracks[c_tid]
                        continue
                    iv = compute_iou_px(c_box, prev_box)
                    if iv >= 0.30 and iv > best_iou:
                        best_iou, matched_tid = iv, c_tid
                if matched_tid is None:
                    matched_tid = next_candidate_tid
                    next_candidate_tid += 1
                active_cand_tracks[matched_tid] = (c_box, cur_s_idx)
                bbox_norm = [round(c_box[0] / w_orig, 4), round(c_box[1] / h_orig, 4), round(c_box[2] / w_orig, 4), round(c_box[3] / h_orig, 4)]
                cand_entry = {
                    "track_id": matched_tid,
                    "branch_source": "traffic_sign",
                    "class": "traffic_sign",
                    "yolo_code": "CANDIDATE_SIGN",
                    "confidence": 0.0,
                    "frame_idx": raw_idx,
                    "sampled_idx": cur_s_idx,
                    "timestamp": s_info["timestamp"],
                    "bbox_normalized": bbox_norm,
                    "bbox_pixel": c_box,
                }
                dets_in_frame.append(cand_entry)
                tracks_summary.setdefault(
                    matched_tid,
                    {"track_id": matched_tid, "branch_source": "traffic_sign", "class": "traffic_sign", "yolo_code": "CANDIDATE_SIGN", "appearances": []},
                )["appearances"].append(cand_entry)

        frame_records.append(
            {
                "frame_idx": raw_idx,
                "sampled_idx": cur_s_idx,
                "timestamp": s_info["timestamp"],
                "sign_detections": dets_in_frame,
            }
        )

    # Apply Bidirectional Track Stitching & Internal Gap Interpolation across all sign tracks
    tracks_summary, stitched_per_frame = _stitch_and_interpolate_sign_tracks(
        tracks_summary, sampled_frames, w_orig, h_orig
    )
    for fr in frame_records:
        fr["sign_detections"] = stitched_per_frame.get(int(fr["frame_idx"]), [])

    valid_tracks: Dict[int, Dict[str, Any]] = {}
    dropped_tids = set()
    for tid, tr in tracks_summary.items():
        apps = tr["appearances"]
        if tr["yolo_code"] == "CANDIDATE_SIGN" and len(apps) < 2:
            dropped_tids.add(tid)
            continue
        is_unconfirmed_single = (1000 <= tid < CANDIDATE_SIGN_TRACK_ID_OFFSET) and len(apps) < 2
        max_conf = round(max((float(a["confidence"]) for a in apps), default=0.0), 4)
        clean_code = extract_clean_sign_code(tr["yolo_code"])
        valid_qcvn = clean_code not in ("UNKNOWN", "Camera", "CANDIDATE_SIGN")
        yolo_confident = bool(
            valid_qcvn
            and (not is_unconfirmed_single)
            and ((max_conf >= YOLO_SIGN_CONFIDENT_THRESH and len(apps) >= 2) or (max_conf >= YOLO_SIGN_SINGLE_FRAME_CONF_THRESH and len(apps) >= 2))
        )
        tr["max_confidence"] = max_conf
        tr["yolo_confident"] = yolo_confident
        for a in apps:
            a["yolo_confident"] = yolo_confident
        valid_tracks[tid] = tr

    if dropped_tids:
        for fr in frame_records:
            fr["sign_detections"] = [d for d in fr["sign_detections"] if int(d["track_id"]) not in dropped_tids]

    return {
        "step_id": STEP_ID,
        "step_name": STEP_NAME,
        "step_description": STEP_DESCRIPTION,
        "video_id": data_1_2["video_id"],
        "video_filename": data_1_2["video_filename"],
        "video_path": data_1_2["video_path"],
        "video_metadata": data_1_2["video_metadata"],
        "total_sign_tracks": len(valid_tracks),
        "confident_yolo_tracks": sum(1 for t in valid_tracks.values() if t["yolo_confident"]),
        "dinov2_candidate_tracks": sum(1 for t in valid_tracks.values() if not t["yolo_confident"]),
        "sign_tracks_summary": list(valid_tracks.values()),
        "frame_detections": frame_records,
    }


def run_step_2_1(
    step_1_2_dir: Path = STEP_1_2_DIR,
    output_dir: Path = STEP_2_1_DIR,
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
    sign_model = None
    saved_files: List[Path] = []
    t0 = time.time()

    try:
        for p_in in tqdm(in_files, desc=f"[Step {STEP_ID}: YOLOv26l + Bi-Stitch Traffic Signs]"):
            with open(p_in, "r", encoding="utf-8") as f:
                d_1_2 = json.load(f)
            vid_id = d_1_2["video_id"]
            out_json = get_substep_json_path(output_dir, vid_id)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            vis_folder = out_json.parent / "visualization"

            f_cache = frames_cache_by_vid.get(vid_id) if frames_cache_by_vid else None
            if out_json.exists() and not overwrite:
                with open(out_json, "r", encoding="utf-8") as f:
                    d_2_1 = json.load(f)
            else:
                if sign_model is None:
                    sign_model = YOLO(str(CHECKPOINT_TRAFFIC_SIGN))
                d_2_1 = infer_traffic_signs_for_video(sign_model, d_1_2, device, use_fp16, frames_cache=f_cache)
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump(d_2_1, f, indent=2, ensure_ascii=False)

            if visualize and (overwrite or not (vis_folder / "2.1_traffic_sign_preview.mp4").exists()):
                visualize_step_2_1(d_2_1, vis_folder, frames_cache=f_cache)

            saved_files.append(out_json)
    finally:
        if sign_model is not None:
            del sign_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"  -> Completed {STEP_NAME} ({len(saved_files)} video(s)) in {time.time() - t0:.2f}s")
    return saved_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Step {STEP_ID}: {STEP_NAME}")
    parser.add_argument("--step-1-2-dir", type=Path, default=STEP_1_2_DIR)
    parser.add_argument("--output-dir", type=Path, default=STEP_2_1_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_step_2_1(args.step_1_2_dir, args.output_dir, args.limit, args.video, args.overwrite)
