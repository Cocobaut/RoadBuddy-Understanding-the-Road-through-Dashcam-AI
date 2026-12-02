"""
RoadBuddy AI - Phase 1 Inference: Sub-Step 4.3 (4.3_vietocr_recognition)
========================================================================
OCR Stage 2: Runs VietOCR (`vgg_transformer` + `vietocr_best.pth`) on the
DBNet text line regions detected in Sub-Step 4.2 to read Vietnamese text & numbers.
"""

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from PIL import Image
import torch
from tqdm import tqdm

from config import (
    CHECKPOINT_OCR_VIETOCR,
    STEP_4_2_DIR,
    STEP_4_3_DIR,
    ensure_output_directories,
    get_substep_json_path,
)
from visualizer import visualize_step_4_3

STEP_ID = "4.3"
STEP_NAME = "4.3_vietocr_recognition"
STEP_DESCRIPTION = "OCR Giai đoạn 2: Nhận diện chữ viết tiếng Việt & con số trên biển báo bằng VietOCR"


def init_vietocr_predictor(device: torch.device):
    import vietocr.model.vocab as vocab_mod
    import vietocr.tool.logger as logger_mod
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor

    def _safe_logger_init(self_log, fname):
        path, _ = os.path.split(fname)
        if path:
            os.makedirs(path, exist_ok=True)
        self_log.logger = open(fname, "a", encoding="utf-8")

    logger_mod.Logger.__init__ = _safe_logger_init

    def _safe_vocab_encode(self_voc, chars):
        char_map = {"°": "o", "º": "o", "–": "-", "—": "-", "“": '"', "”": '"', "‘": "'", "’": "'", "…": "...", "•": "*", "·": "*", "²": "2", "³": "3"}
        encoded = [self_voc.c2i[char_map.get(c, c)] for c in chars if char_map.get(c, c) in self_voc.c2i]
        return [self_voc.go] + encoded + [self_voc.eos]

    vocab_mod.Vocab.encode = _safe_vocab_encode

    cfg = Cfg.load_config_from_name("vgg_transformer")
    cfg["weights"] = str(CHECKPOINT_OCR_VIETOCR)
    cfg["device"] = str(device)
    cfg["cnn"]["pretrained"] = False
    cfg["predictor"]["beamsearch"] = False
    return Predictor(cfg)


def recognize_text_for_video(predictor, data_4_2: Dict[str, Any]) -> Dict[str, Any]:
    tracks_out: List[Dict[str, Any]] = []
    for tr in data_4_2.get("tracks_with_text_boxes", []):
        rec_lines: List[Dict[str, Any]] = []
        texts: List[str] = []

        if tr["branch_source"] == "traffic_sign" and predictor is not None:
            c_path = Path(tr.get("best_crop_path", ""))
            crop_bgr = cv2.imread(str(c_path)) if c_path.exists() else None
            if crop_bgr is not None:
                orig_h, orig_w = crop_bgr.shape[:2]
                crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                db_lines = tr.get("dbnet_detected_lines", [])

                if db_lines:
                    for ln in db_lines:
                        x1, y1, x2, y2 = ln["line_bbox"]
                        sub_rgb = crop_rgb[max(0, y1) : min(orig_h, y2), max(0, x1) : min(orig_w, x2)]
                        try:
                            txt = str(predictor.predict(Image.fromarray(sub_rgb))).strip() if sub_rgb.size > 0 else ""
                        except Exception:
                            txt = ""
                        if txt:
                            texts.append(txt)
                        rec_lines.append({"line_bbox": ln["line_bbox"], "dbnet_score": ln["dbnet_score"], "text": txt})
                else:
                    # Numeric multi-digit fallback only (prevents single-letter hallucinations on arrow/symbol signs)
                    try:
                        txt_full = str(predictor.predict(Image.fromarray(crop_rgb))).strip()
                    except Exception:
                        txt_full = ""
                    if txt_full and any(ch.isdigit() for ch in txt_full) and len(txt_full) >= 2:
                        texts.append(txt_full)
                        rec_lines.append({"line_bbox": [0, 0, orig_w, orig_h], "dbnet_score": 0.0, "text": txt_full})

        tracks_out.append(
            {
                **tr,
                "ocr_text": " ".join(texts).strip(),
                "ocr_detected_lines": rec_lines,
            }
        )

    return {
        "step_id": STEP_ID,
        "step_name": STEP_NAME,
        "step_description": STEP_DESCRIPTION,
        "video_id": data_4_2["video_id"],
        "video_filename": data_4_2["video_filename"],
        "video_path": data_4_2["video_path"],
        "video_metadata": data_4_2["video_metadata"],
        "tracks_with_ocr": tracks_out,
    }


def run_step_4_3(
    step_4_2_dir: Path = STEP_4_2_DIR,
    output_dir: Path = STEP_4_3_DIR,
    limit: Optional[int] = None,
    video_name: Optional[str] = None,
    overwrite: bool = False,
    visualize: bool = True,
) -> List[Path]:
    ensure_output_directories(output_dir.parent)
    output_dir.mkdir(parents=True, exist_ok=True)

    if video_name:
        vid = Path(video_name).stem
        p = get_substep_json_path(step_4_2_dir, vid)
        in_files = [p] if p.exists() else []
    else:
        in_files = sorted(step_4_2_dir.rglob(f"*_{step_4_2_dir.name}.json"))

    if limit is not None and limit > 0:
        in_files = in_files[:limit]
    if not in_files:
        raise FileNotFoundError(f"No Step 4.2 JSON files found in {step_4_2_dir}")

    print(f"\n[{STEP_ID}] {STEP_NAME} — {STEP_DESCRIPTION}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    predictor = None
    saved_files: List[Path] = []
    t0 = time.time()

    try:
        for p_in in tqdm(in_files, desc=f"[Step {STEP_ID}: VietOCR Recognition]"):
            with open(p_in, "r", encoding="utf-8") as f:
                d_4_2 = json.load(f)
            vid_id = d_4_2["video_id"]
            out_json = get_substep_json_path(output_dir, vid_id)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            vis_folder = out_json.parent / "visualization"

            if out_json.exists() and not overwrite:
                with open(out_json, "r", encoding="utf-8") as f:
                    d_4_3 = json.load(f)
            else:
                if predictor is None:
                    predictor = init_vietocr_predictor(device=device)
                d_4_3 = recognize_text_for_video(predictor, d_4_2)
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump(d_4_3, f, indent=2, ensure_ascii=False)

            if visualize and (overwrite or not (vis_folder / "4.3_vietocr_recognition_summary.jpg").exists()):
                visualize_step_4_3(d_4_3, vis_folder)

            saved_files.append(out_json)
    finally:
        if predictor is not None:
            del predictor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"  -> Completed {STEP_NAME} ({len(saved_files)} video(s)) in {time.time() - t0:.2f}s")
    return saved_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Step {STEP_ID}: {STEP_NAME}")
    parser.add_argument("--step-4-2-dir", type=Path, default=STEP_4_2_DIR)
    parser.add_argument("--output-dir", type=Path, default=STEP_4_3_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_step_4_3(args.step_4_2_dir, args.output_dir, args.limit, args.video, args.overwrite)
