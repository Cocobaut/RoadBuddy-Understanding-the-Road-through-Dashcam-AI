"""
RoadBuddy AI - Phase 4 Inference Pipeline: Multimodal VLM (Qwen2.5-VL) Legal Reasoning
======================================================================================
Takes inputs from Phase 2 (`Dataset/Dataset_Inference/Phase_2`) and Phase 3
(`Dataset/Dataset_Inference/Phase_3`) and executes Phase 4 Multimodal VLM Reasoning
using the fine-tuned `Qwen/Qwen2.5-VL-7B-Instruct` LoRA + Vision-Language Merger
checkpoint (`src/Phase_4/Train/outputs/checkpoint/qwen25_vl_last_lora_hf` or `best`).

Output Directory Structure per Video (`Dataset/Dataset_Inference/Phase_4/<video_id>/`):
  ├── input/                                      (Full packaged Phase 2 + Phase 3 inputs for this video)
  │   ├── <video_id>_phase2_grounding.json        (Phase 2 temporal grounding & Top-K keyframes JSON)
  │   ├── <video_id>_phase3_rag_retrieval.json    (Phase 3 Hybrid Graph-RAG retrieved legal chunks JSON)
  │   ├── <video_id>_questions.json               (Questions & choices)
  │   ├── <video_id>_phase1_scenes.json           (Phase 1 scene metadata forwarded via Phase 3)
  │   ├── <video_id>_phase1_tracks.json           (Phase 1 identified sign tracks forwarded via Phase 3)
  │   ├── grounded_keyframes/<question_id>/*.jpg  (Top-4 Keyframes from Phase 2)
  │   ├── active_crops/*.jpg                      (High-res sign/light crops from Phase 1/2)
  │   ├── retrieved_contexts/*.md                 (Formatted legal contexts from Phase 3)
  │   └── vectors/<video_id>_rag_vectors.pt       (768-D RAG vector bundle from Phase 3)
  └── output/                                     (Phase 4 Multimodal VLM Reasoning outputs)
      ├── <video_id>_phase4_reasoning.json        (Master structured Phase 4 JSON: final answer, exact VLM
      │                                            logit probabilities, calibrated per-option scores A/B/C/D,
      │                                            temporal evidence, RAG citations, full CoT text & metrics)
      ├── reports/<question_id>_decision_report.md (Vietnamese Legal Decision & Evidence Report)
      └── visualizations/<question_id>_phase4_decision.png (Multi-panel visual decision dashboard)

Usage (Local Machine):
  1. Full VLM Inference (on local GPU >= 7.5 GB VRAM):
       python "src\\Phase_4\\Inference\\Local\\run_phase4_inference.py"
  2. Fast Logit-Only VLM Mode (skips 1400-token autoregressive CoT, runs in ~1.5s/question):
       python "src\\Phase_4\\Inference\\Local\\run_phase4_inference.py" --fast-logit-only
  3. Low-VRAM Laptop Mode (RTX 3050 4GB + CPU Offload):
       python "src\\Phase_4\\Inference\\Local\\run_phase4_inference.py" --allow-cpu-offload --fast-logit-only
  4. Prepare `input/` folders only (for packaging & uploading to Colab/Drive):
       python "src\\Phase_4\\Inference\\Local\\run_phase4_inference.py" --prepare-inputs-only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure current folder (`Local/`) and shared `Visualize/` folder are on sys.path
_LOCAL_DIR = Path(__file__).resolve().parent
_VISUALIZE_DIR = _LOCAL_DIR.parent / "Visualize"
sys.path.insert(0, str(_LOCAL_DIR))
sys.path.insert(0, str(_VISUALIZE_DIR))
import config as cfg
from prompt_builder import collect_multimodal_images_for_question
from visualizer import (
    build_decision_report_markdown,
    render_phase4_decision_dashboard,
    safe_win_path,
)
from vlm_reasoner import Qwen25VLLegalReasoner, detect_hardware_profile


def safe_copy_file(src: Path, dst: Path) -> None:
    """Copies a file safely across deep Windows paths."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(safe_win_path(src), "rb") as f_in, open(safe_win_path(dst), "wb") as f_out:
        shutil.copyfileobj(f_in, f_out, length=1024 * 1024)


def copy_tree_files(src_dir: Path, dst_dir: Path, pattern: str = "*") -> int:
    """Recursively copies matching files from src_dir to dst_dir."""
    if not src_dir.exists():
        return 0
    count = 0
    for f_path in src_dir.rglob(pattern):
        if f_path.is_file():
            rel = f_path.relative_to(src_dir)
            safe_copy_file(f_path, dst_dir / rel)
            count += 1
    return count


def prepare_phase4_video_input_folder(
    video_id: str,
    phase2_root: Path,
    phase3_root: Path,
    phase4_video_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any], Path]:
    """
    Populates `Dataset/Dataset_Inference/Phase_4/<video_id>/input/` from
    Phase 2 (`Dataset_Inference/Phase_2/<video_id>`) and Phase 3 (`Dataset_Inference/Phase_3/<video_id>`),
    and returns `(phase2_data, phase3_data, input_dir)`.
    """
    p2_dir = phase2_root / video_id
    p3_dir = phase3_root / video_id

    p2_json = p2_dir / "outputs" / f"{video_id}_phase2_grounding.json"
    p3_json = p3_dir / "outputs" / f"{video_id}_phase3_rag_retrieval.json"

    if not p2_json.exists():
        raise FileNotFoundError(f"Phase 2 grounding JSON not found: {p2_json}")
    if not p3_json.exists():
        raise FileNotFoundError(f"Phase 3 RAG retrieval JSON not found: {p3_json}")

    input_dir = phase4_video_dir / "input"
    output_dir = phase4_video_dir / "output"
    for d in [
        input_dir,
        input_dir / "grounded_keyframes",
        input_dir / "active_crops",
        input_dir / "retrieved_contexts",
        input_dir / "vectors",
        output_dir,
        output_dir / "reports",
        output_dir / "visualizations",
    ]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy Phase 2 & Phase 3 Master JSONs into `input/`
    safe_copy_file(p2_json, input_dir / f"{video_id}_phase2_grounding.json")
    safe_copy_file(p3_json, input_dir / f"{video_id}_phase3_rag_retrieval.json")

    # 2. Copy forwarded Phase 3 inputs (questions, phase1_scenes, phase1_tracks)
    p3_inputs_dir = p3_dir / "inputs"
    for fname in [
        f"{video_id}_questions.json",
        f"{video_id}_phase1_scenes.json",
        f"{video_id}_phase1_tracks.json",
    ]:
        src_f = p3_inputs_dir / fname
        if src_f.exists():
            safe_copy_file(src_f, input_dir / fname)

    # 3. Copy Phase 2 grounded keyframes (prefer clean RGB keyframes) and active sign crops
    kf_src = p3_inputs_dir / "grounded_keyframes"
    if not kf_src.exists():
        kf_src = p2_dir / "outputs" / "keyframes"
    copy_tree_files(kf_src, input_dir / "grounded_keyframes", "*.jpg")

    crops_src = p3_inputs_dir / "active_crops"
    if not crops_src.exists():
        crops_src = p2_dir / "outputs" / "crops"
    copy_tree_files(crops_src, input_dir / "active_crops", "*.jpg")

    # 4. Copy Phase 3 retrieved legal contexts (.md) and vector bundle (.pt)
    copy_tree_files(p3_dir / "outputs" / "retrieved_contexts", input_dir / "retrieved_contexts", "*.md")
    pt_vec = p3_dir / "outputs" / "vectors" / f"{video_id}_rag_vectors.pt"
    if pt_vec.exists():
        safe_copy_file(pt_vec, input_dir / "vectors" / pt_vec.name)

    with open(safe_win_path(p2_json), "r", encoding="utf-8") as f:
        phase2_data = json.load(f)
    with open(safe_win_path(p3_json), "r", encoding="utf-8") as f:
        phase3_data = json.load(f)

    return phase2_data, phase3_data, input_dir


def process_single_video(
    video_id: str,
    reasoner: Optional[Qwen25VLLegalReasoner],
    phase2_root: Path,
    phase3_root: Path,
    out_root: Path,
    prepare_inputs_only: bool = False,
) -> Dict[str, Any]:
    """Runs Phase 4 inference for a single video and writes `input/` and `output/`."""
    t0 = time.time()
    print("\n" + "-" * 85)
    print(f"[Phase 4 Inference] Processing Video: {video_id}")
    print("-" * 85)

    video_out_dir = out_root / video_id
    output_dir = video_out_dir / "output"
    reports_dir = output_dir / "reports"
    viz_dir = output_dir / "visualizations"

    phase2_data, phase3_data, input_dir = prepare_phase4_video_input_folder(
        video_id=video_id,
        phase2_root=phase2_root,
        phase3_root=phase3_root,
        phase4_video_dir=video_out_dir,
    )
    print(f"  -> Prepared Phase 4 `input/` folder from Phase 2 & Phase 3: {input_dir}")

    if prepare_inputs_only or reasoner is None:
        return {
            "video_id": video_id,
            "status": "inputs_prepared_only",
            "input_dir": str(input_dir),
            "output_dir": str(output_dir),
        }

    # Index Phase 2 grounding by question_id
    p2_by_qid = {
        str(q["question_id"]): q
        for q in phase2_data.get("questions_grounding", [])
    }

    question_results: List[Dict[str, Any]] = []
    for q_rag in phase3_data.get("questions_rag_retrieval", []):
        q_id = str(q_rag["question_id"])
        q_grounding = p2_by_qid.get(q_id, {})

        image_blocks, image_meta = collect_multimodal_images_for_question(
            q_rag=q_rag,
            q_grounding=q_grounding,
            phase4_input_dir=input_dir,
        )

        q_res = reasoner.reason_question(
            q_rag=q_rag,
            q_grounding=q_grounding,
            image_blocks=image_blocks,
            image_meta=image_meta,
        )

        # Save Vietnamese Markdown Decision Report
        report_md = build_decision_report_markdown(video_id=video_id, q_res=q_res)
        report_path = reports_dir / f"{q_id}_decision_report.md"
        with open(safe_win_path(report_path), "w", encoding="utf-8") as f:
            f.write(report_md)

        # Save Visual Decision Dashboard PNG
        viz_path = viz_dir / f"{q_id}_phase4_decision.png"
        render_phase4_decision_dashboard(video_id=video_id, q_res=q_res, save_path=viz_path)

        q_res["output_artifact_paths"] = {
            "decision_report_md": f"output/reports/{q_id}_decision_report.md",
            "decision_dashboard_png": f"output/visualizations/{q_id}_phase4_decision.png",
        }
        question_results.append(q_res)

        dec = q_res["final_decision"]
        gt = q_res.get("evaluation_vs_ground_truth") or {}
        gt_tag = ""
        if gt:
            gt_tag = f" | GT={gt['ground_truth_letter']} ({'OK' if gt['is_correct_final_calibrated'] else 'WRONG'})"
        print(
            f"  -> [{q_id}] Pred={dec['predicted_letter']} (Conf={dec['calibrated_confidence']*100:.1f}%, "
            f"Logit={dec['vlm_logit_top1_letter']}, CoT={dec['vlm_cot_parsed_letter']}){gt_tag} "
            f"[{q_res['inference_latency_sec']:.1f}s]"
        )

    # Aggregate video-level metrics
    elapsed = round(time.time() - t0, 2)
    gt_evals = [q["evaluation_vs_ground_truth"] for q in question_results if q.get("evaluation_vs_ground_truth")]
    n_gt = len(gt_evals)
    video_metrics = {
        "num_questions": len(question_results),
        "final_calibrated_accuracy": round(
            sum(1 for g in gt_evals if g.get("is_correct_final_calibrated")) / max(1, n_gt), 4
        ) if n_gt else None,
        "vlm_logit_only_accuracy": round(
            sum(1 for g in gt_evals if g.get("is_correct_vlm_logit_only")) / max(1, n_gt), 4
        ) if n_gt else None,
        "vlm_cot_only_accuracy": round(
            sum(1 for g in gt_evals if g.get("is_correct_vlm_cot_only")) / max(1, n_gt), 4
        ) if n_gt else None,
        "processing_time_sec": elapsed,
    }

    master_payload = {
        "video_id": video_id,
        "phase": "Phase_4_Multimodal_VLM_Legal_Reasoning",
        "model_info": {
            "base_model": reasoner.base_model_name,
            "lora_adapter_dir": str(reasoner.adapter_dir),
            "hardware": reasoner.hw,
            "dual_scoring_weights": {
                "w_vlm_logit": cfg.W_VLM_LOGIT if reasoner.run_full_cot_generation else 0.85,
                "w_vlm_cot": cfg.W_VLM_COT if reasoner.run_full_cot_generation else 0.0,
                "w_rag_alignment": cfg.W_RAG_ALIGN,
            },
            "full_cot_generation_enabled": reasoner.run_full_cot_generation,
        },
        "input_summary": {
            "phase2_grounding_file": f"input/{video_id}_phase2_grounding.json",
            "phase3_rag_retrieval_file": f"input/{video_id}_phase3_rag_retrieval.json",
            "questions_file": f"input/{video_id}_questions.json",
            "grounded_keyframes_dir": "input/grounded_keyframes",
            "active_crops_dir": "input/active_crops",
            "retrieved_contexts_dir": "input/retrieved_contexts",
        },
        "video_reasoning_metrics": video_metrics,
        "questions_reasoning": question_results,
    }

    out_json_path = output_dir / f"{video_id}_phase4_reasoning.json"
    with open(safe_win_path(out_json_path), "w", encoding="utf-8") as f:
        json.dump(master_payload, f, ensure_ascii=False, indent=2)

    print(f"  -> Saved Phase 4 output JSON to: {out_json_path} ({elapsed:.2f}s)")
    return master_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RoadBuddy AI - Phase 4 Inference (Qwen2.5-VL-7B + LoRA + Dual-Pass Calibration)"
    )
    parser.add_argument(
        "--videos",
        nargs="*",
        default=cfg.DEFAULT_TARGET_VIDEOS,
        help="List of video IDs present in Dataset/Dataset_Inference/Phase_2 & Phase_3.",
    )
    parser.add_argument(
        "--phase2-dir",
        type=str,
        default=str(cfg.PHASE2_INFERENCE_ROOT),
        help="Root directory of Phase 2 inference results.",
    )
    parser.add_argument(
        "--phase3-dir",
        type=str,
        default=str(cfg.PHASE3_INFERENCE_ROOT),
        help="Root directory of Phase 3 inference results.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(cfg.PHASE4_INFERENCE_OUT_ROOT),
        help="Output root directory for Phase 4 inference results.",
    )
    parser.add_argument(
        "--adapter-dir",
        type=str,
        default=str(cfg.resolve_default_adapter_dir()),
        help="Path to fine-tuned Qwen2.5-VL LoRA adapter directory (best or last).",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=cfg.BASE_MODEL_NAME,
        help="Base HuggingFace model ID (default: Qwen/Qwen2.5-VL-7B-Instruct).",
    )
    parser.add_argument(
        "--fast-logit-only",
        action="store_true",
        help="Skip long 1400-token CoT generation and run fast single-pass VLM Option-Logit Calibration.",
    )
    parser.add_argument(
        "--allow-cpu-offload",
        action="store_true",
        help="Allow hybrid GPU+CPU offloading on GPUs with < 7.5 GB VRAM (e.g. RTX 3050 4GB).",
    )
    parser.add_argument(
        "--prepare-inputs-only",
        action="store_true",
        help="Only assemble `Dataset/Dataset_Inference/Phase_4/<video_id>/input/` folders without loading the 7B model.",
    )
    args = parser.parse_args()

    # Deduplicate video list while preserving order
    target_videos: List[str] = []
    for v in args.videos:
        v_clean = v.strip()
        if v_clean and v_clean not in target_videos:
            target_videos.append(v_clean)

    phase2_root = Path(args.phase2_dir)
    phase3_root = Path(args.phase3_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    reasoner: Optional[Qwen25VLLegalReasoner] = None
    if not args.prepare_inputs_only:
        reasoner = Qwen25VLLegalReasoner(
            adapter_dir=Path(args.adapter_dir),
            base_model_name=args.base_model,
            use_4bit=True,
            allow_cpu_offload=args.allow_cpu_offload,
            run_full_cot_generation=(not args.fast_logit_only),
        )

    all_results = []
    for vid in target_videos:
        res = process_single_video(
            video_id=vid,
            reasoner=reasoner,
            phase2_root=phase2_root,
            phase3_root=phase3_root,
            out_root=out_root,
            prepare_inputs_only=args.prepare_inputs_only,
        )
        all_results.append(res)

    print("\n" + "=" * 85)
    if args.prepare_inputs_only:
        print(f"[Phase 4 Input Preparation Complete] Prepared {len(all_results)} video `input/` folders in: {out_root}")
    else:
        total_q = sum(r["video_reasoning_metrics"]["num_questions"] for r in all_results)
        accs = [
            r["video_reasoning_metrics"]["final_calibrated_accuracy"]
            for r in all_results
            if r["video_reasoning_metrics"].get("final_calibrated_accuracy") is not None
        ]
        mean_acc = (sum(accs) / len(accs) * 100.0) if accs else 0.0
        print(f"[Phase 4 Inference Complete] Processed {len(all_results)} videos ({total_q} questions) -> {out_root}")
        print(f"  * Mean Final Calibrated Accuracy: {mean_acc:.2f}%")
        for r in all_results:
            m = r["video_reasoning_metrics"]
            print(
                f"  * {r['video_id']}: {m['num_questions']} Qs | "
                f"Final Acc={(m['final_calibrated_accuracy'] or 0)*100:.1f}% | "
                f"Logit Acc={(m['vlm_logit_only_accuracy'] or 0)*100:.1f}% | "
                f"Time={m['processing_time_sec']:.1f}s"
            )
    print("=" * 85)


if __name__ == "__main__":
    main()
