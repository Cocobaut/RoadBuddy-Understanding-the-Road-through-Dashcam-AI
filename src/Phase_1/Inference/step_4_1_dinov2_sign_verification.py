"""
RoadBuddy AI - Phase 1 Inference: Sub-Step 4.1 (4.1_dinov2_sign_verification)
=============================================================================
Matches optimal sign crops from Sub-Step 3.2 against 6,384 QCVN 41:2019 vectors
using `dinov2_vitl14` (`traffic_sign_embeddings_db.pt`):
  - Rescues uncertain YOLO sign candidates (`yolo_confident == False`) if cosine
    similarity >= `DINOV2_FALLBACK_ACCEPT_THRESH` (0.45).
  - DISCARDS (`loại bỏ`) candidates that fail both YOLOv26l & DINOv2!
"""

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from tqdm import tqdm

from config import (
    CHECKPOINT_DINOV2_DB,
    DINOV2_FALLBACK_ACCEPT_THRESH,
    DINOV2_IMG_SIZE,
    DINOV2_SIMILARITY_OVERRIDE_THRESH,
    STEP_3_2_DIR,
    STEP_4_1_DIR,
    YOLO_HIGH_CONF_KEEP_THRESH,
    ensure_output_directories,
    get_substep_json_path,
)
from models import extract_clean_sign_code, map_sign_code_to_semantic_class
from visualizer import visualize_step_4_1

STEP_ID = "4.1"
STEP_NAME = "4.1_dinov2_sign_verification"
STEP_DESCRIPTION = "Đối khớp Vector DINOv2 (6,384 mẫu QCVN 41:2019) & Loại bỏ ứng viên nhiễu không phải biển báo"


class DINOv2SignVerifier:
    def __init__(self, device: torch.device, use_fp16: bool = True):
        self.device = device
        self.use_fp16 = bool(use_fp16 and device.type == "cuda")

        dino_db = torch.load(str(CHECKPOINT_DINOV2_DB), map_location="cpu", weights_only=False)
        raw_embeds = dino_db["embeddings"]
        t_emb = raw_embeds.float() if isinstance(raw_embeds, torch.Tensor) else torch.from_numpy(np.asarray(raw_embeds, dtype=np.float32))
        self.db_embeddings = F.normalize(t_emb, p=2, dim=1).to(self.device)
        self.db_categories: List[str] = dino_db.get("categories", [])
        self.db_sign_names: List[str] = dino_db.get("sign_names", [])
        model_name = dino_db.get("model_name", "dinov2_vitl14")

        self.dinov2_model = torch.hub.load("facebookresearch/dinov2", model_name, verbose=False).to(self.device).eval()
        self.transform = transforms.Compose(
            [
                transforms.Resize((DINOV2_IMG_SIZE, DINOV2_IMG_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def query_crop(self, crop_bgr: np.ndarray, top_k: int = 3) -> List[Dict[str, Any]]:
        pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        inp = self.transform(pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=self.use_fp16):
                feat = self.dinov2_model(inp)
            feat = F.normalize(feat.float(), p=2, dim=1)
            sims = torch.matmul(self.db_embeddings, feat.squeeze(0))
            top_vals, top_idxs = torch.topk(sims, k=min(top_k, sims.shape[0]))

        matches: List[Dict[str, Any]] = []
        for rank, (sc, idx) in enumerate(zip(top_vals.cpu().tolist(), top_idxs.cpu().tolist()), start=1):
            raw_name = self.db_sign_names[idx] if idx < len(self.db_sign_names) else "UNKNOWN"
            matches.append(
                {
                    "rank": rank,
                    "code": extract_clean_sign_code(raw_name),
                    "raw_sign_name": raw_name,
                    "category": self.db_categories[idx] if idx < len(self.db_categories) else "",
                    "similarity": round(float(sc), 4),
                }
            )
        return matches

    def verify_video_tracks(self, data_3_2: Dict[str, Any]) -> Dict[str, Any]:
        verified_tracks: List[Dict[str, Any]] = []
        discarded_tracks: List[Dict[str, Any]] = []

        for tr in data_3_2.get("extracted_tracks", []):
            branch_source = tr["branch_source"]
            raw_yolo_code = tr["yolo_code"]
            yolo_code = extract_clean_sign_code(raw_yolo_code) if raw_yolo_code != "CANDIDATE_SIGN" else "CANDIDATE_SIGN"
            yolo_confident = bool(tr.get("yolo_confident", True))
            max_yolo_conf = float(tr.get("max_yolo_confidence", 0.0))
            top_crops = tr.get("top_crops", [])

            dinov2_matches: List[Dict[str, Any]] = []
            identification_source = "yolov26l" if branch_source == "traffic_sign" else "yolov26_light"
            final_code = yolo_code
            selected_crop_path = tr.get("best_crop_path")

            if branch_source == "traffic_sign":
                p1 = Path(selected_crop_path) if selected_crop_path else None
                crop1 = cv2.imread(str(p1)) if (p1 and p1.exists()) else None
                if crop1 is not None:
                    dinov2_matches = self.query_crop(crop1, top_k=3)
                    sim1 = dinov2_matches[0]["similarity"] if dinov2_matches else 0.0
                    if (not yolo_confident) and sim1 < DINOV2_FALLBACK_ACCEPT_THRESH and len(top_crops) > 1:
                        p2 = Path(top_crops[1]["crop_path"])
                        crop2 = cv2.imread(str(p2)) if p2.exists() else None
                        if crop2 is not None:
                            m2 = self.query_crop(crop2, top_k=3)
                            if m2 and m2[0]["similarity"] > sim1:
                                dinov2_matches = m2
                                selected_crop_path = str(p2)

                top1_code = dinov2_matches[0]["code"] if dinov2_matches else None
                top1_sim = float(dinov2_matches[0]["similarity"]) if dinov2_matches else 0.0

                if not yolo_confident:
                    if top1_code and top1_code not in ("UNKNOWN", "Camera", "CANDIDATE_SIGN") and top1_sim >= DINOV2_FALLBACK_ACCEPT_THRESH:
                        final_code = top1_code
                        identification_source = "dinov2_fallback"
                    else:
                        discarded_tracks.append(
                            {
                                "track_id": tr["track_id"],
                                "yolo_code": raw_yolo_code,
                                "max_yolo_confidence": round(max_yolo_conf, 4),
                                "dinov2_top1_code": top1_code,
                                "dinov2_similarity": round(top1_sim, 4),
                                "best_frame_idx": tr["best_frame_idx"],
                                "best_crop_path": selected_crop_path,
                                "discard_reason": f"YOLOv26l uncertain ({max_yolo_conf:.2f}) & DINOv2 sim ({top1_sim:.4f}) < {DINOV2_FALLBACK_ACCEPT_THRESH}",
                            }
                        )
                        continue
                else:
                    if (
                        top1_code
                        and top1_code not in ("UNKNOWN", "Camera")
                        and max_yolo_conf < YOLO_HIGH_CONF_KEEP_THRESH
                        and top1_sim >= DINOV2_SIMILARITY_OVERRIDE_THRESH
                    ):
                        final_code = top1_code
                        identification_source = "yolov26l+dinov2_refined"

            verified_tracks.append(
                {
                    **tr,
                    "yolo_code": yolo_code,
                    "final_code": final_code,
                    "class": map_sign_code_to_semantic_class(final_code, default_type=tr["class"]),
                    "identification_source": identification_source,
                    "best_crop_path": selected_crop_path,
                    "dinov2_top_matches": dinov2_matches,
                }
            )

        return {
            "step_id": STEP_ID,
            "step_name": STEP_NAME,
            "step_description": STEP_DESCRIPTION,
            "video_id": data_3_2["video_id"],
            "video_filename": data_3_2["video_filename"],
            "video_path": data_3_2["video_path"],
            "video_metadata": data_3_2["video_metadata"],
            "total_verified_tracks": len(verified_tracks),
            "total_discarded_tracks": len(discarded_tracks),
            "verified_tracks": verified_tracks,
            "discarded_tracks": discarded_tracks,
        }


def run_step_4_1(
    step_3_2_dir: Path = STEP_3_2_DIR,
    output_dir: Path = STEP_4_1_DIR,
    limit: Optional[int] = None,
    video_name: Optional[str] = None,
    overwrite: bool = False,
    visualize: bool = True,
) -> List[Path]:
    ensure_output_directories(output_dir.parent)
    output_dir.mkdir(parents=True, exist_ok=True)

    if video_name:
        vid = Path(video_name).stem
        p = get_substep_json_path(step_3_2_dir, vid)
        in_files = [p] if p.exists() else []
    else:
        in_files = sorted(step_3_2_dir.rglob(f"*_{step_3_2_dir.name}.json"))

    if limit is not None and limit > 0:
        in_files = in_files[:limit]
    if not in_files:
        raise FileNotFoundError(f"No Step 3.2 JSON files found in {step_3_2_dir}")

    print(f"\n[{STEP_ID}] {STEP_NAME} — {STEP_DESCRIPTION}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    verifier = None
    saved_files: List[Path] = []
    t0 = time.time()

    try:
        for p_in in tqdm(in_files, desc=f"[Step {STEP_ID}: DINOv2 Sign Verification]"):
            with open(p_in, "r", encoding="utf-8") as f:
                d_3_2 = json.load(f)
            vid_id = d_3_2["video_id"]
            out_json = get_substep_json_path(output_dir, vid_id)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            vis_folder = out_json.parent / "visualization"

            if out_json.exists() and not overwrite:
                with open(out_json, "r", encoding="utf-8") as f:
                    d_4_1 = json.load(f)
            else:
                if verifier is None:
                    verifier = DINOv2SignVerifier(device=device)
                d_4_1 = verifier.verify_video_tracks(d_3_2)
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump(d_4_1, f, indent=2, ensure_ascii=False)

            if visualize and (overwrite or not (vis_folder / "4.1_dinov2_verification_summary.jpg").exists()):
                visualize_step_4_1(d_4_1, vis_folder)

            saved_files.append(out_json)
    finally:
        if verifier is not None:
            del verifier.dinov2_model
            del verifier
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"  -> Completed {STEP_NAME} ({len(saved_files)} video(s)) in {time.time() - t0:.2f}s")
    return saved_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Step {STEP_ID}: {STEP_NAME}")
    parser.add_argument("--step-3-2-dir", type=Path, default=STEP_3_2_DIR)
    parser.add_argument("--output-dir", type=Path, default=STEP_4_1_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_step_4_1(args.step_3_2_dir, args.output_dir, args.limit, args.video, args.overwrite)
