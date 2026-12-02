"""
RoadBuddy AI - Phase 1 Inference: Sub-Step 4.2 (4.2_dbnet_text_detection)
=========================================================================
OCR Stage 1: Runs DBNet (`dbnet_best.pth`, ResNet50 + FPN SegDetector) on
each verified traffic sign crop from Sub-Step 4.1 to localize text line boxes.
"""

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from tqdm import tqdm

from config import (
    CHECKPOINT_OCR_DBNET,
    DBNET_BACKBONE,
    DBNET_BIN_THRESH,
    DBNET_BOX_THRESH,
    DBNET_IMG_SIZE,
    DBNET_UNCLIP_RATIO,
    STEP_4_1_DIR,
    STEP_4_2_DIR,
    ensure_output_directories,
    get_substep_json_path,
)
from models import DBNet, DBPostProcessor
from visualizer import visualize_step_4_2

STEP_ID = "4.2"
STEP_NAME = "4.2_dbnet_text_detection"
STEP_DESCRIPTION = "OCR Giai đoạn 1: Phát hiện vùng dòng chữ trên biển báo đã xác thực bằng DBNet"


class DBNetTextLineDetector:
    def __init__(self, device: torch.device, use_fp16: bool = True):
        self.device = device
        self.use_fp16 = bool(use_fp16 and device.type == "cuda")
        self.dbnet = DBNet(
            backbone_name=DBNET_BACKBONE,
            pretrained=False,
            inner_channels=256,
            k=50,
            thresh_min=DBNET_BIN_THRESH,
            thresh_max=0.7,
            dropout=0.1,
        )
        ckpt_db = torch.load(str(CHECKPOINT_OCR_DBNET), map_location=self.device, weights_only=False)
        db_state = ckpt_db["model_state_dict"] if isinstance(ckpt_db, dict) and "model_state_dict" in ckpt_db else ckpt_db
        self.dbnet.load_state_dict(db_state, strict=True)
        self.dbnet.to(self.device).eval()

        self.postprocessor = DBPostProcessor(
            thresh=DBNET_BIN_THRESH,
            box_thresh=DBNET_BOX_THRESH,
            unclip_ratio=DBNET_UNCLIP_RATIO,
        )
        self.mean_np = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std_np = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def detect_lines(self, crop_bgr: np.ndarray) -> List[Dict[str, Any]]:
        if crop_bgr is None or crop_bgr.size == 0:
            return []
        orig_h, orig_w = crop_bgr.shape[:2]
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(crop_rgb, (DBNET_IMG_SIZE, DBNET_IMG_SIZE))
        norm_img = ((resized.astype(np.float32) / 255.0) - self.mean_np) / self.std_np
        inp = torch.from_numpy(norm_img).permute(2, 0, 1).unsqueeze(0).float().to(self.device)

        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=self.use_fp16):
                prob_map = self.dbnet(inp, is_training=False)
            prob_np = prob_map.squeeze().float().cpu().numpy()

        polygons, scores = self.postprocessor(prob_np, orig_shape=(orig_h, orig_w))
        regions: List[Dict[str, Any]] = []
        for poly, sc in zip(polygons, scores):
            x1 = int(max(0, np.min(poly[:, 0])))
            y1 = int(max(0, np.min(poly[:, 1])))
            x2 = int(min(orig_w, np.max(poly[:, 0])))
            y2 = int(min(orig_h, np.max(poly[:, 1])))
            if (x2 - x1) >= 4 and (y2 - y1) >= 4:
                regions.append({"line_bbox": [x1, y1, x2, y2], "dbnet_score": round(float(sc), 4)})

        regions.sort(key=lambda r: (r["line_bbox"][1], r["line_bbox"][0]))
        return regions

    def process_video(self, data_4_1: Dict[str, Any]) -> Dict[str, Any]:
        enriched: List[Dict[str, Any]] = []
        for tr in data_4_1.get("verified_tracks", []):
            lines: List[Dict[str, Any]] = []
            if tr["branch_source"] == "traffic_sign":
                c_path = Path(tr.get("best_crop_path", ""))
                crop_bgr = cv2.imread(str(c_path)) if c_path.exists() else None
                if crop_bgr is not None:
                    lines = self.detect_lines(crop_bgr)
            enriched.append({**tr, "dbnet_detected_lines": lines})

        return {
            "step_id": STEP_ID,
            "step_name": STEP_NAME,
            "step_description": STEP_DESCRIPTION,
            "video_id": data_4_1["video_id"],
            "video_filename": data_4_1["video_filename"],
            "video_path": data_4_1["video_path"],
            "video_metadata": data_4_1["video_metadata"],
            "total_tracks_checked": len(enriched),
            "tracks_with_text_boxes": enriched,
        }


def run_step_4_2(
    step_4_1_dir: Path = STEP_4_1_DIR,
    output_dir: Path = STEP_4_2_DIR,
    limit: Optional[int] = None,
    video_name: Optional[str] = None,
    overwrite: bool = False,
    visualize: bool = True,
) -> List[Path]:
    ensure_output_directories(output_dir.parent)
    output_dir.mkdir(parents=True, exist_ok=True)

    if video_name:
        vid = Path(video_name).stem
        p = get_substep_json_path(step_4_1_dir, vid)
        in_files = [p] if p.exists() else []
    else:
        in_files = sorted(step_4_1_dir.rglob(f"*_{step_4_1_dir.name}.json"))

    if limit is not None and limit > 0:
        in_files = in_files[:limit]
    if not in_files:
        raise FileNotFoundError(f"No Step 4.1 JSON files found in {step_4_1_dir}")

    print(f"\n[{STEP_ID}] {STEP_NAME} — {STEP_DESCRIPTION}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    detector = None
    saved_files: List[Path] = []
    t0 = time.time()

    try:
        for p_in in tqdm(in_files, desc=f"[Step {STEP_ID}: DBNet Text Detection]"):
            with open(p_in, "r", encoding="utf-8") as f:
                d_4_1 = json.load(f)
            vid_id = d_4_1["video_id"]
            out_json = get_substep_json_path(output_dir, vid_id)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            vis_folder = out_json.parent / "visualization"

            if out_json.exists() and not overwrite:
                with open(out_json, "r", encoding="utf-8") as f:
                    d_4_2 = json.load(f)
            else:
                if detector is None:
                    detector = DBNetTextLineDetector(device=device)
                d_4_2 = detector.process_video(d_4_1)
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump(d_4_2, f, indent=2, ensure_ascii=False)

            if visualize and (overwrite or not (vis_folder / "4.2_dbnet_text_detection_summary.jpg").exists()):
                visualize_step_4_2(d_4_2, vis_folder)

            saved_files.append(out_json)
    finally:
        if detector is not None:
            del detector.dbnet
            del detector
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"  -> Completed {STEP_NAME} ({len(saved_files)} video(s)) in {time.time() - t0:.2f}s")
    return saved_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Step {STEP_ID}: {STEP_NAME}")
    parser.add_argument("--step-4-1-dir", type=Path, default=STEP_4_1_DIR)
    parser.add_argument("--output-dir", type=Path, default=STEP_4_2_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_step_4_2(args.step_4_1_dir, args.output_dir, args.limit, args.video, args.overwrite)
