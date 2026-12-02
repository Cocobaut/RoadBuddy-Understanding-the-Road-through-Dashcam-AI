"""
RoadBuddy AI - Phase 1 Inference: Sub-Step 2.3 (2.3_lane_and_ego_offset)
========================================================================
Branch 2: Runs CLRNet (72-point 4-lane curves) + Bidirectional Temporal Lane Tracker
(Forward Pass + Backward Pass + Optical-Flow Yaw Gating + Cross-Fade Interpolation):
  1. Forward Pass (t = 0 -> N-1): Tracks locked lanes and coasts through occlusions/crosswalks
     when Lucas-Kanade Optical Flow confirms straight translation (`tịnh tiến`).
  2. Backward Pass (t = N-1 -> 0): Propagates locked lanes backward into occluded initial
     frames (e.g., Frame 0..8 when a truck blocks the road ahead) on the same straight segment.
  3. Bidirectional Fusion:
     - Both locked -> Zero-phase average (eliminates EMA lag).
     - Both coasting -> Distance-weighted cross-fade interpolation (eliminates drift & re-lock jumps).
     - Backward coasting only -> Recovers initial frames before first visual lock.
     - Sharp turn (|cum_yaw| > threshold) -> Cancels coasting cleanly in both directions.
"""

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

from config import (
    CHECKPOINT_LANE_CLRNET,
    CLRNET_EMA_COORD_ALPHA,
    CLRNET_EMA_PROB_ALPHA,
    CLRNET_EXIST_THRESH,
    CLRNET_IMG_H,
    CLRNET_IMG_W,
    CLRNET_MAX_COAST_FRAMES,
    CLRNET_MAX_LANES,
    CLRNET_MAX_TURN_YAW_NORM,
    CLRNET_MIN_LOCK_FRAMES,
    CLRNET_NUM_POINTS,
    LANE_CENTER_TOLERANCE_PIXELS,
    STEP_1_2_DIR,
    STEP_2_3_DIR,
    ensure_output_directories,
    get_substep_json_path,
)
from models import CLRNet
from visualizer import decode_specific_frames, visualize_step_2_3

STEP_ID = "2.3"
STEP_NAME = "2.3_lane_and_ego_offset"
STEP_DESCRIPTION = "Nhánh 2: Nhận diện 4 làn đường 72 điểm & Ego-Offset bằng CLRNet + Bidirectional Optical-Flow Tracker"


class CLRNetBidirectionalLaneTracker:
    def __init__(self, device: torch.device, use_fp16: bool = True):
        self.device = device
        self.use_fp16 = bool(use_fp16 and device.type == "cuda")
        self.lane_model = CLRNet(num_points=CLRNET_NUM_POINTS, max_lanes=CLRNET_MAX_LANES, dropout_rate=0.2)
        ckpt_lane = torch.load(str(CHECKPOINT_LANE_CLRNET), map_location=self.device, weights_only=False)
        state_dict = ckpt_lane["model_state_dict"] if isinstance(ckpt_lane, dict) and "model_state_dict" in ckpt_lane else ckpt_lane
        self.lane_model.load_state_dict(state_dict, strict=True)
        self.lane_model.to(self.device).eval()

        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.sample_ys_norm = np.linspace(0.44, 1.0, CLRNET_NUM_POINTS, dtype=np.float32)
        self.yaw_row_weights = np.linspace(0.65, 0.25, CLRNET_NUM_POINTS, dtype=np.float32)

    @staticmethod
    def _extract_horizon_gray(frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        return cv2.resize(
            cv2.cvtColor(frame_bgr[int(0.16 * h) : int(0.44 * h), int(0.12 * w) : int(0.88 * w)], cv2.COLOR_BGR2GRAY),
            (320, 96),
        )

    @staticmethod
    def _compute_yaw_shift(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
        pts_prev = cv2.goodFeaturesToTrack(prev_gray, maxCorners=80, qualityLevel=0.04, minDistance=8)
        if pts_prev is None or len(pts_prev) < 8:
            return 0.0
        pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts_prev, None, winSize=(15, 15), maxLevel=2)
        if pts_curr is None or status is None:
            return 0.0
        valid = status.flatten() == 1
        if int(np.sum(valid)) < 6:
            return 0.0
        return float(np.median((pts_curr[valid, 0, 0] - pts_prev[valid, 0, 0]) / 320.0))

    def _run_unidirectional_pass(
        self,
        raw_probs_seq: List[np.ndarray],
        raw_coords_seq: List[np.ndarray],
        yaw_seq: List[float],
    ) -> List[List[Dict[str, Any]]]:
        """
        Runs a single directional pass (Forward or Backward) over N frames.
        Returns `states[t][lane_idx]` with keys: `active`, `mode`, `conf`, `coords`, `coast_age`.
        """
        n_frames = len(raw_probs_seq)
        ema_probs: Optional[np.ndarray] = None
        tracked_coords: Optional[np.ndarray] = None
        locked_conf = np.zeros(CLRNET_MAX_LANES, dtype=np.float32)
        lock_streak = np.zeros(CLRNET_MAX_LANES, dtype=np.int32)
        coast_age = np.zeros(CLRNET_MAX_LANES, dtype=np.int32)
        cum_yaw = np.zeros(CLRNET_MAX_LANES, dtype=np.float32)

        all_states: List[List[Dict[str, Any]]] = []

        for t in range(n_frames):
            rp = raw_probs_seq[t]
            rc = raw_coords_seq[t]
            yaw_dx = yaw_seq[t]

            if ema_probs is None or tracked_coords is None:
                ema_probs = rp.copy()
                tracked_coords = rc.copy()
            else:
                ema_probs = CLRNET_EMA_PROB_ALPHA * rp + (1.0 - CLRNET_EMA_PROB_ALPHA) * ema_probs

            frame_lane_states: List[Dict[str, Any]] = []
            for idx in range(CLRNET_MAX_LANES):
                cand_conf = float(max(rp[idx], ema_probs[idx]))
                obs_active = bool(cand_conf >= CLRNET_EXIST_THRESH and rp[idx] >= 0.26)

                if obs_active:
                    if lock_streak[idx] == 0 and coast_age[idx] == 0:
                        tracked_coords[idx] = rc[idx].copy()
                    else:
                        blend_a = 0.50 if coast_age[idx] > 0 else CLRNET_EMA_COORD_ALPHA
                        tracked_coords[idx] = blend_a * rc[idx] + (1.0 - blend_a) * tracked_coords[idx]
                    lock_streak[idx] += 1
                    coast_age[idx] = 0
                    cum_yaw[idx] = 0.0
                    locked_conf[idx] = cand_conf
                    frame_lane_states.append(
                        {
                            "active": True,
                            "mode": "locked",
                            "conf": cand_conf,
                            "coords": tracked_coords[idx].copy(),
                            "coast_age": 0,
                        }
                    )
                elif lock_streak[idx] >= CLRNET_MIN_LOCK_FRAMES and coast_age[idx] < CLRNET_MAX_COAST_FRAMES:
                    cum_yaw[idx] += yaw_dx
                    if abs(cum_yaw[idx]) <= CLRNET_MAX_TURN_YAW_NORM:
                        coast_age[idx] += 1
                        step_shift = float(np.clip(yaw_dx, -0.012, 0.012))
                        tracked_coords[idx] = np.clip(
                            tracked_coords[idx] + step_shift * self.yaw_row_weights,
                            -0.05,
                            1.05,
                        )
                        eff_conf = float(max(CLRNET_EXIST_THRESH, locked_conf[idx] * (0.99 ** coast_age[idx])))
                        frame_lane_states.append(
                            {
                                "active": True,
                                "mode": "coasting",
                                "conf": eff_conf,
                                "coords": tracked_coords[idx].copy(),
                                "coast_age": int(coast_age[idx]),
                            }
                        )
                    else:
                        lock_streak[idx] = 0
                        coast_age[idx] = 0
                        cum_yaw[idx] = 0.0
                        frame_lane_states.append({"active": False, "mode": "lost", "conf": 0.0, "coords": None, "coast_age": 0})
                else:
                    lock_streak[idx] = 0
                    coast_age[idx] = 0
                    cum_yaw[idx] = 0.0
                    frame_lane_states.append({"active": False, "mode": "lost", "conf": 0.0, "coords": None, "coast_age": 0})

            all_states.append(frame_lane_states)

        return all_states

    def _build_frame_ego_dict(
        self,
        fused_lanes: List[Tuple[int, str, float, np.ndarray]],
        w_orig: int,
    ) -> Dict[str, Any]:
        lane_names = ["left_outer", "left_inner", "right_inner", "right_outer"]
        detected_lanes: Dict[str, Any] = {}
        bottom_slice = slice(CLRNET_NUM_POINTS - 12, CLRNET_NUM_POINTS)

        for idx, tracking_mode, eff_conf, xs_norm in fused_lanes:
            lname = lane_names[idx]
            xs_px = xs_norm * w_orig
            bottom_valid_xs = [float(x) for x in xs_px[bottom_slice] if 0 <= x < w_orig]
            anchor_x = float(np.median(bottom_valid_xs)) if bottom_valid_xs else float(xs_px[-1])

            pts_bu: List[List[float]] = []
            last_xn: Optional[float] = None
            for pt_i in range(CLRNET_NUM_POINTS - 1, -1, -1):
                xn, yn = float(xs_norm[pt_i]), float(self.sample_ys_norm[pt_i])
                if 0.0 <= xn < 1.0:
                    if last_xn is not None and abs(xn - last_xn) > 0.08:
                        break
                    pts_bu.append([round(xn, 4), round(yn, 4)])
                    last_xn = xn

            pts_norm = list(reversed(pts_bu))
            if len(pts_norm) >= 5:
                xs_arr = np.pad(np.array([p[0] for p in pts_norm], dtype=np.float32), (2, 2), mode="edge")
                sm_xs = np.convolve(xs_arr, np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float32), mode="valid")
                pts_norm = [[round(float(sx), 4), pts_norm[k][1]] for k, sx in enumerate(sm_xs)]

            if len(pts_norm) >= 3:
                detected_lanes[lname] = {
                    "confidence": round(float(eff_conf), 4),
                    "bottom_x_px": round(anchor_x, 2),
                    "tracking_mode": tracking_mode,
                    "points_normalized": pts_norm,
                }

        frame_center_x = w_orig / 2.0
        left_x = detected_lanes.get("left_inner", {}).get("bottom_x_px") or detected_lanes.get("left_outer", {}).get("bottom_x_px")
        right_x = detected_lanes.get("right_inner", {}).get("bottom_x_px") or detected_lanes.get("right_outer", {}).get("bottom_x_px")

        if left_x is not None and right_x is not None and right_x > left_x:
            offset_pixels = round(float(frame_center_x - 0.5 * (left_x + right_x)), 2)
        elif left_x is not None:
            offset_pixels = round(float(frame_center_x - (left_x + 0.22 * w_orig)), 2)
        elif right_x is not None:
            offset_pixels = round(float(frame_center_x - (right_x - 0.22 * w_orig)), 2)
        else:
            offset_pixels = 0.0

        if not detected_lanes:
            lane_status = "unknown"
        elif abs(offset_pixels) <= LANE_CENTER_TOLERANCE_PIXELS:
            lane_status = "center_aligned"
        elif offset_pixels < -LANE_CENTER_TOLERANCE_PIXELS:
            lane_status = "drifting_left"
        else:
            lane_status = "drifting_right"

        return {"offset_pixels": offset_pixels, "lane_status": lane_status, "detected_lanes": detected_lanes}

    def infer_video(self, data_1_2: Dict[str, Any], frames_cache: Optional[Dict[int, np.ndarray]] = None) -> Dict[str, Any]:
        video_path = Path(data_1_2["video_path"])
        sampled_frames = data_1_2["sampled_frames"]
        f_map = decode_specific_frames(video_path, [int(f["frame_idx"]) for f in sampled_frames], frames_cache)

        # ----------------------------------------------------------------------
        # Stage A: Single-Pass CLRNet Inference + Optical Flow Yaw Measurement
        # ----------------------------------------------------------------------
        valid_s_infos: List[Dict[str, Any]] = []
        raw_probs_seq: List[np.ndarray] = []
        raw_coords_seq: List[np.ndarray] = []
        yaw_fwd_seq: List[float] = []
        prev_gray: Optional[np.ndarray] = None
        w_orig = int(data_1_2.get("video_metadata", {}).get("width", 1280) or 1280)

        for s_info in sampled_frames:
            raw_idx = int(s_info["frame_idx"])
            frame_bgr = f_map.get(raw_idx)
            if frame_bgr is None:
                continue
            w_orig = frame_bgr.shape[1]

            resized = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), (CLRNET_IMG_W, CLRNET_IMG_H))
            normed = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
            tensor_in = torch.from_numpy(normed.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=self.use_fp16):
                    preds = self.lane_model(tensor_in)
                rp = torch.sigmoid(preds["cls_logits"][0]).float().cpu().numpy()
                rc = preds["coords"][0].float().cpu().numpy()

            curr_gray = self._extract_horizon_gray(frame_bgr)
            yaw_dx = 0.0 if prev_gray is None else self._compute_yaw_shift(prev_gray, curr_gray)
            prev_gray = curr_gray

            valid_s_infos.append(s_info)
            raw_probs_seq.append(rp)
            raw_coords_seq.append(rc)
            yaw_fwd_seq.append(yaw_dx)

        n_frames = len(valid_s_infos)

        # ----------------------------------------------------------------------
        # Stage B: Forward Pass (0 -> N-1) & Backward Pass (N-1 -> 0)
        # ----------------------------------------------------------------------
        fwd_states = self._run_unidirectional_pass(raw_probs_seq, raw_coords_seq, yaw_fwd_seq)

        # Reverse sequences for Backward Tracking: reverse yaw at step k is -yaw_fwd[n - k]
        rev_probs = list(reversed(raw_probs_seq))
        rev_coords = list(reversed(raw_coords_seq))
        rev_yaws = [0.0] + [-yaw_fwd_seq[n_frames - k] for k in range(1, n_frames)]
        bwd_states_rev = self._run_unidirectional_pass(rev_probs, rev_coords, rev_yaws)
        bwd_states = list(reversed(bwd_states_rev))

        # ----------------------------------------------------------------------
        # Stage C: Bidirectional Fusion (Zero-Phase Lock + Cross-Fade Coasting)
        # ----------------------------------------------------------------------
        frame_lanes: List[Dict[str, Any]] = []
        by_frame: Dict[int, Dict[str, Any]] = {}

        for t, s_info in enumerate(valid_s_infos):
            fused_lanes: List[Tuple[int, str, float, np.ndarray]] = []
            for idx in range(CLRNET_MAX_LANES):
                fs = fwd_states[t][idx]
                bs = bwd_states[t][idx]

                if fs["active"] and bs["active"]:
                    if fs["mode"] == "locked" and bs["mode"] == "locked":
                        coords_out = 0.5 * fs["coords"] + 0.5 * bs["coords"]
                        conf_out = max(fs["conf"], bs["conf"])
                        fused_lanes.append((idx, "locked", conf_out, coords_out))
                    elif fs["mode"] == "locked":
                        fused_lanes.append((idx, "locked", fs["conf"], fs["coords"]))
                    elif bs["mode"] == "locked":
                        fused_lanes.append((idx, "locked", bs["conf"], bs["coords"]))
                    else:
                        # Both forward & backward coasting across an intermediate gap -> smooth distance-weighted cross-fade
                        f_age = max(1, fs["coast_age"])
                        b_age = max(1, bs["coast_age"])
                        w_fwd = float(b_age) / float(f_age + b_age)
                        w_bwd = float(f_age) / float(f_age + b_age)
                        coords_out = w_fwd * fs["coords"] + w_bwd * bs["coords"]
                        conf_out = w_fwd * fs["conf"] + w_bwd * bs["conf"]
                        fused_lanes.append((idx, "bidirectional_coasting", conf_out, coords_out))
                elif fs["active"]:
                    mode_out = "locked" if fs["mode"] == "locked" else "forward_coasting"
                    fused_lanes.append((idx, mode_out, fs["conf"], fs["coords"]))
                elif bs["active"]:
                    # Recovers occluded initial frames (e.g., Frame 0..8) via backward coasting on same road segment!
                    mode_out = "locked" if bs["mode"] == "locked" else "backward_coasting"
                    fused_lanes.append((idx, mode_out, bs["conf"], bs["coords"]))

            ego_pos = self._build_frame_ego_dict(fused_lanes, w_orig=w_orig)
            raw_idx = int(s_info["frame_idx"])
            rec = {"frame_idx": raw_idx, "sampled_idx": s_info["sampled_idx"], "timestamp": s_info["timestamp"], "ego_position": ego_pos}
            frame_lanes.append(rec)
            by_frame[raw_idx] = rec

        scene_ego_positions: List[Dict[str, Any]] = []
        for sc in data_1_2.get("scenes", []):
            f_indices = sc["frame_indices"]
            offsets = [by_frame[fi]["ego_position"]["offset_pixels"] for fi in f_indices if fi in by_frame and by_frame[fi]["ego_position"]["lane_status"] != "unknown"]
            if offsets:
                med_off = round(float(np.median(offsets)), 2)
                if abs(med_off) <= LANE_CENTER_TOLERANCE_PIXELS:
                    l_st = "center_aligned"
                elif med_off < -LANE_CENTER_TOLERANCE_PIXELS:
                    l_st = "drifting_left"
                else:
                    l_st = "drifting_right"
            else:
                med_off, l_st = 0.0, "unknown"
            scene_ego_positions.append({"scene_id": sc["scene_id"], "frame_indices": f_indices, "ego_position": {"offset_pixels": med_off, "lane_status": l_st}})

        return {
            "step_id": STEP_ID,
            "step_name": STEP_NAME,
            "step_description": STEP_DESCRIPTION,
            "video_id": data_1_2["video_id"],
            "video_filename": data_1_2["video_filename"],
            "video_path": data_1_2["video_path"],
            "video_metadata": data_1_2["video_metadata"],
            "tracking_algorithm": "Bidirectional CLRNet + Lucas-Kanade Optical-Flow Coasting (Forward + Backward + Cross-Fade)",
            "active_ego_scenes": sum(1 for s in scene_ego_positions if s["ego_position"]["lane_status"] != "unknown"),
            "scene_ego_positions": scene_ego_positions,
            "frame_lanes": frame_lanes,
        }


def run_step_2_3(
    step_1_2_dir: Path = STEP_1_2_DIR,
    output_dir: Path = STEP_2_3_DIR,
    limit: Optional[int] = None,
    video_name: Optional[str] = None,
    overwrite: bool = False,
    visualize: bool = True,
    frames_cache_by_vid: Optional[Dict[str, Dict[int, np.ndarray]]] = None,
) -> List[Path]:
    ensure_output_directories(output_dir.parent.parent if output_dir.parent.name.startswith("Step_") else output_dir.parent)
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
    engine = None
    saved_files: List[Path] = []
    t0 = time.time()

    try:
        for p_in in tqdm(in_files, desc=f"[Step {STEP_ID}: Bidirectional CLRNet Lane]"):
            with open(p_in, "r", encoding="utf-8") as f:
                d_1_2 = json.load(f)
            vid_id = d_1_2["video_id"]
            out_json = get_substep_json_path(output_dir, vid_id)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            vis_folder = out_json.parent / "visualization"

            f_cache = frames_cache_by_vid.get(vid_id) if frames_cache_by_vid else None
            if out_json.exists() and not overwrite:
                with open(out_json, "r", encoding="utf-8") as f:
                    d_2_3 = json.load(f)
            else:
                if engine is None:
                    engine = CLRNetBidirectionalLaneTracker(device=device)
                d_2_3 = engine.infer_video(d_1_2, frames_cache=f_cache)
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump(d_2_3, f, indent=2, ensure_ascii=False)

            if visualize and (overwrite or not (vis_folder / "2.3_lane_tracking_preview.mp4").exists()):
                visualize_step_2_3(d_2_3, vis_folder, frames_cache=f_cache)

            saved_files.append(out_json)
    finally:
        if engine is not None:
            del engine.lane_model
            del engine
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"  -> Completed {STEP_NAME} ({len(saved_files)} video(s)) in {time.time() - t0:.2f}s")
    return saved_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Step {STEP_ID}: {STEP_NAME}")
    parser.add_argument("--step-1-2-dir", type=Path, default=STEP_1_2_DIR)
    parser.add_argument("--output-dir", type=Path, default=STEP_2_3_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_step_2_3(args.step_1_2_dir, args.output_dir, args.limit, args.video, args.overwrite)
