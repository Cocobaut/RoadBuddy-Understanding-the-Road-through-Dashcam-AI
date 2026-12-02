"""
Standalone Phase 4 Report, Dashboard Renderer & Instant Ensemble Recalibrator
===========================================================================
Reads `<video_id>_phase4_reasoning.json` from `Dataset/Dataset_Inference/Phase_4/<video_id>/output/`
(whether produced by `Local/` OR downloaded from Google Colab `Drive/`) and:
  1. (Optional `--recalibrate`): Recomputes `final_calibrated_score`, `predicted_letter`,
     `predicted_answer`, `verdict`, and `video_reasoning_metrics` in < 1 second using updated
     Dual-Scoring Ensemble weights (default: 0.70 CoT + 0.20 Logit + 0.10 RAG — tuned for Epoch 3 Best)
     WITHOUT re-running the 7B VLM!
  2. Renders / re-renders:
       - `output/reports/<question_id>_decision_report.md`
       - `output/visualizations/<question_id>_phase4_decision.png`

Usage:
  1. Re-render reports & dashboards only:
       python "src\\Phase_4\\Inference\\Visualize\\render_phase4_outputs.py"
  2. Instant Recalibrate (0.70 CoT / 0.20 Logit / 0.10 RAG) + Re-render all reports & dashboards:
       python "src\\Phase_4\\Inference\\Visualize\\render_phase4_outputs.py" --recalibrate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visualizer import (
    build_decision_report_markdown,
    render_phase4_decision_dashboard,
    safe_win_path,
)

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_PHASE4_DIR = PROJECT_ROOT / "Dataset" / "Dataset_Inference" / "Phase_4"


def recalibrate_video_payload(
    data: Dict[str, Any],
    w_cot: float,
    w_logit: float,
    w_rag: float,
) -> Dict[str, Any]:
    """Recomputes final_calibrated_score & final_decision from saved per-option component scores."""
    gt_evals = []
    for q_res in data.get("questions_reasoning", []):
        opts = q_res.get("option_evaluations", [])
        if not opts:
            continue

        raw_fused = {}
        for o in opts:
            let = o["option_letter"]
            raw_fused[let] = (
                w_cot * float(o.get("vlm_cot_score", 0.0))
                + w_logit * float(o.get("vlm_logit_probability", 0.0))
                + w_rag * float(o.get("rag_alignment_score", 0.0))
            )

        tot = sum(raw_fused.values()) or 1.0
        norm_scores = {k: round(v / tot, 4) for k, v in raw_fused.items()}
        best_let = max(norm_scores.keys(), key=lambda k: norm_scores[k])
        best_opt = next(o for o in opts if o["option_letter"] == best_let)

        for o in opts:
            let = o["option_letter"]
            o["final_calibrated_score"] = norm_scores[let]
            o["verdict"] = "CHÍNH XÁC" if let == best_let else "LOẠI"

        dec = q_res["final_decision"]
        dec["predicted_letter"] = best_let
        dec["predicted_answer"] = best_opt["option_text"]
        dec["calibrated_confidence"] = norm_scores[best_let]

        ev_gt = q_res.get("evaluation_vs_ground_truth") or {}
        if ev_gt and ev_gt.get("ground_truth_letter"):
            ev_gt["is_correct_final_calibrated"] = bool(best_let == ev_gt["ground_truth_letter"])
            gt_evals.append(ev_gt)

    if "model_info" in data:
        data["model_info"]["dual_scoring_weights"] = {
            "w_vlm_cot": w_cot,
            "w_vlm_logit": w_logit,
            "w_rag_alignment": w_rag,
        }

    if gt_evals and "video_reasoning_metrics" in data:
        n_gt = len(gt_evals)
        data["video_reasoning_metrics"]["final_calibrated_accuracy"] = round(
            sum(1 for g in gt_evals if g.get("is_correct_final_calibrated")) / max(1, n_gt), 4
        )
    return data


def render_video_outputs(
    video_dir: Path,
    recalibrate: bool = False,
    w_cot: float = 0.70,
    w_logit: float = 0.20,
    w_rag: float = 0.10,
) -> int:
    video_id = video_dir.name
    json_path = video_dir / "output" / f"{video_id}_phase4_reasoning.json"
    if not json_path.exists():
        print(f"[Skip] Chưa có file kết quả Phase 4 JSON tại: {json_path}")
        return 0

    with open(safe_win_path(json_path), "r", encoding="utf-8") as f:
        data = json.load(f)

    if recalibrate:
        data = recalibrate_video_payload(data, w_cot=w_cot, w_logit=w_logit, w_rag=w_rag)
        with open(safe_win_path(json_path), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        acc = (data.get("video_reasoning_metrics") or {}).get("final_calibrated_accuracy")
        acc_str = f" | New Final Acc={acc*100:.1f}%" if acc is not None else ""
        print(f"[Recalibrate] {video_id}: CoT={w_cot}, Logit={w_logit}, RAG={w_rag}{acc_str}")

    reports_dir = video_dir / "output" / "reports"
    viz_dir = video_dir / "output" / "visualizations"
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for q_res in data.get("questions_reasoning", []):
        q_id = str(q_res["question_id"])

        report_md = build_decision_report_markdown(video_id=video_id, q_res=q_res)
        with open(safe_win_path(reports_dir / f"{q_id}_decision_report.md"), "w", encoding="utf-8") as f:
            f.write(report_md)

        render_phase4_decision_dashboard(
            video_id=video_id,
            q_res=q_res,
            save_path=viz_dir / f"{q_id}_phase4_decision.png",
            video_dir=video_dir,
        )
        count += 1

    print(f"[OK] Đã xuất {count} báo cáo (.md) & dashboard (.png) cho video: {video_id}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render Phase 4 Markdown Reports & Decision Dashboards (with optional instant --recalibrate)."
    )
    parser.add_argument(
        "--phase4-dir",
        type=str,
        default=str(DEFAULT_PHASE4_DIR),
        help="Root directory of Phase 4 inference outputs (Dataset/Dataset_Inference/Phase_4).",
    )
    parser.add_argument(
        "--videos",
        nargs="*",
        default=None,
        help="Optional list of specific video IDs to render. Defaults to all video subfolders found.",
    )
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="Recompute final_calibrated_score & predicted_answer in JSON using --w-cot/--w-logit/--w-rag before rendering.",
    )
    parser.add_argument("--w-cot", type=float, default=0.70, help="Weight for VLM CoT score (default: 0.70).")
    parser.add_argument("--w-logit", type=float, default=0.20, help="Weight for VLM Logit probability (default: 0.20).")
    parser.add_argument("--w-rag", type=float, default=0.10, help="Weight for RAG lexical alignment (default: 0.10).")
    args = parser.parse_args()

    phase4_root = Path(args.phase4_dir)
    if not phase4_root.exists():
        raise FileNotFoundError(f"Phase 4 directory not found: {phase4_root}")

    if args.videos:
        target_dirs: List[Path] = [phase4_root / v.strip() for v in args.videos if v.strip()]
    else:
        target_dirs = sorted(p for p in phase4_root.iterdir() if p.is_dir() and not p.name.startswith("_"))

    total = 0
    for vdir in target_dirs:
        total += render_video_outputs(
            vdir,
            recalibrate=args.recalibrate,
            w_cot=args.w_cot,
            w_logit=args.w_logit,
            w_rag=args.w_rag,
        )

    print(f"\n[Done] Đã trực quan hóa tổng cộng {total} câu hỏi trong: {phase4_root}")


if __name__ == "__main__":
    main()
