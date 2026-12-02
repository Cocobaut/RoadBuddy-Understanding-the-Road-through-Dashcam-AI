"""
Phase 4 Shared Visualizer & Markdown Decision Report Generator
==============================================================
Shared visualization & reporting module used by BOTH:
  - `src/Phase_4/Inference/Local/run_phase4_inference.py` (live rendering during local runs)
  - `src/Phase_4/Inference/Visualize/render_phase4_outputs.py` (standalone re-rendering for
    JSON outputs downloaded from Google Colab/Drive or produced locally)

Generates:
  1. `output/reports/<question_id>_decision_report.md`:
     Structured Vietnamese Legal Reasoning Report (temporal evidence, cited QCVN 41 / Decree 168
     RAG provisions, per-option score table A/B/C/D, VLM CoT explanation, and final verdict).
  2. `output/visualizations/<question_id>_phase4_decision.png`:
     Multi-panel Decision Dashboard showing:
       - Top-Left  : Grounded Phase 2 Keyframe
       - Top-Middle: High-Res Active Sign Crop (or Keyframe #2)
       - Top-Right : Per-Option Final Calibrated Score vs VLM Logit Probability Bar Chart
       - Bottom    : Legal RAG Citations & Final Answer Summary Box
"""

from __future__ import annotations

import os
import textwrap
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def safe_win_path(p: Path) -> str:
    s = str(p.resolve())
    if os.name == "nt" and len(s) >= 245 and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def _resolve_image_path(img_record: Dict[str, Any], video_dir: Optional[Path] = None) -> Optional[Path]:
    """
    Resolves an image path across both Local (Windows) and Colab/Drive (Linux) JSON outputs.
    Prefers `video_dir / relative_path` so JSONs downloaded from Colab render cleanly on Windows.
    """
    rel = img_record.get("relative_path")
    if video_dir is not None and rel:
        cand = video_dir / Path(str(rel))
        if cand.exists():
            return cand
    abs_p = img_record.get("absolute_path")
    if abs_p:
        cand = Path(str(abs_p))
        if cand.exists():
            return cand
    return None


def build_decision_report_markdown(video_id: str, q_res: Dict[str, Any]) -> str:
    """Formats the Phase 4 inference result into a readable Vietnamese Markdown report."""
    q_id = q_res["question_id"]
    dec = q_res["final_decision"]
    temp = q_res["temporal_evidence"]
    ev_gt = q_res.get("evaluation_vs_ground_truth") or {}

    lines = [
        f"# [RoadBuddy AI - Phase 4 VLM Decision Report] `{video_id}` | `{q_id}`",
        "",
        "## 1. Kết luận & Đáp án cuối cùng",
        f"- **Câu hỏi**: {q_res['question']}",
        f"- **Đáp án dự đoán (Final Calibrated)**: **`{dec['predicted_answer']}`** (Độ tin cậy: **`{dec['calibrated_confidence']*100:.2f}%`**)",
        f"- **VLM Logit Top-1**: `{dec['vlm_logit_top1_letter']}` | **VLM CoT Parsed**: `{dec['vlm_cot_parsed_letter']}`",
    ]
    if ev_gt:
        status_str = "✅ CHÍNH XÁC" if ev_gt.get("is_correct_final_calibrated") else "❌ SAI LỆCH"
        lines.append(
            f"- **Đối chiếu Ground-Truth**: `{ev_gt.get('ground_truth_answer')}` -> **{status_str}**"
        )

    lines.extend([
        "",
        "## 2. Bằng chứng Khung hình & Thời gian (Phase 2 Temporal Grounding)",
        f"- **Thời điểm bằng chứng chính**: `t = {temp['primary_timestamp_sec']:.2f}s` (`Frame #{temp['primary_frame_idx']}`, điểm $S'_t = {temp['phase2_keyframe_score_S_prime_t']:.3f}$)",
        "- **Hình ảnh đa phương thức đưa vào Qwen2.5-VL**:",
    ])
    for im in temp.get("attached_multimodal_images", []):
        lines.append(f"  - `{im['image_role']}`: `{im['relative_path']}`")

    lines.extend([
        "",
        "## 3. Bảng Chấm điểm & Phân tích từng phương án (Dual-Pass Calibration)",
        "",
        "| Phương án | Điểm Tổng Hợp | VLM Logit Prob | VLM CoT Score | RAG Alignment | Kết luận | Giải thích |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for opt in q_res.get("option_evaluations", []):
        lines.append(
            f"| **{opt['option_letter']}** ({opt['option_text']}) | "
            f"**{opt['final_calibrated_score']*100:.1f}%** | "
            f"{opt['vlm_logit_probability']*100:.1f}% | "
            f"{opt['vlm_cot_score']*100:.1f}% | "
            f"{opt['rag_alignment_score']*100:.1f}% | "
            f"**{opt['verdict']}** | {opt['rationale']} |"
        )

    lines.extend([
        "",
        "## 4. Căn cứ Pháp luật từ Hybrid Graph-RAG (Phase 3)",
    ])
    for r in q_res.get("rag_legal_evidence", []):
        lines.append(
            f"- **[RAG #{r['rank']}] `{r['entity_id']}` — {r['name']}** "
            f"(Graph-RRF=`{r.get('rrf_graph_score')}`, Cosine=`{r.get('dense_cosine_sim')}`, "
            f"Method=`{r.get('retrieval_method')}`)"
        )

    raw_gen = (q_res.get("vlm_raw_generation") or {}).get("generated_cot_response", "")
    if raw_gen:
        lines.extend([
            "",
            "## 5. Toàn văn Suy luận của Qwen2.5-VL (`<suy_luận_pháp_lý>`)",
            "```text",
            raw_gen,
            "```",
        ])

    return "\n".join(lines)


def render_phase4_decision_dashboard(
    video_id: str,
    q_res: Dict[str, Any],
    save_path: Path,
    video_dir: Optional[Path] = None,
) -> None:
    """Renders a 3-panel visual dashboard for a Phase 4 VLM reasoning decision."""
    temp = q_res["temporal_evidence"]
    opts = q_res.get("option_evaluations", [])
    dec = q_res["final_decision"]
    rag_list = q_res.get("rag_legal_evidence", [])
    ev_gt = q_res.get("evaluation_vs_ground_truth") or {}

    # Infer video_dir automatically from `save_path` (`<video_dir>/output/visualizations/<q_id>.png`)
    if video_dir is None and len(save_path.parents) >= 3:
        video_dir = save_path.parents[2]

    fig = plt.figure(figsize=(17, 9.5), dpi=130)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 0.95], width_ratios=[1.1, 0.7, 1.25], hspace=0.32, wspace=0.20)

    # Panel 1 (Top-Left): Primary Grounded Keyframe
    ax_kf = fig.add_subplot(gs[0, 0])
    kf_imgs = [im for im in temp.get("attached_multimodal_images", []) if im["image_role"].startswith("phase2_keyframe")]
    kf_path = _resolve_image_path(kf_imgs[0], video_dir) if kf_imgs else None
    if kf_path is not None:
        bgr = cv2.imread(safe_win_path(kf_path))
        if bgr is not None:
            ax_kf.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            ax_kf.set_title(
                f"Evidence Keyframe: Frame #{temp['primary_frame_idx']} (t={temp['primary_timestamp_sec']:.2f}s)",
                fontsize=10.2, fontweight="bold"
            )
    ax_kf.axis("off")

    # Panel 2 (Top-Middle): High-Res Active Sign Crop (or Keyframe #2)
    ax_crop = fig.add_subplot(gs[0, 1])
    crop_imgs = [im for im in temp.get("attached_multimodal_images", []) if im["image_role"] == "high_res_sign_crop"]
    second_img = crop_imgs[0] if crop_imgs else (kf_imgs[1] if len(kf_imgs) > 1 else None)
    second_path = _resolve_image_path(second_img, video_dir) if second_img else None
    if second_path is not None:
        bgr2 = cv2.imread(safe_win_path(second_path))
        if bgr2 is not None:
            ax_crop.imshow(cv2.cvtColor(bgr2, cv2.COLOR_BGR2RGB))
            title2 = (
                f"Zoomed Crop: {second_img.get('crop_name', '')}"
                if crop_imgs
                else f"Keyframe #2 (t={second_img.get('timestamp_sec', 0):.2f}s)"
            )
            ax_crop.set_title(title2, fontsize=9.8, fontweight="bold")
    ax_crop.axis("off")

    # Panel 3 (Top-Right): Per-Option Calibrated Score vs VLM Logit Probability Bar Chart
    ax_bar = fig.add_subplot(gs[0, 2])
    letters = [o["option_letter"] for o in opts]
    final_sc = [o["final_calibrated_score"] * 100.0 for o in opts]
    logit_sc = [o["vlm_logit_probability"] * 100.0 for o in opts]
    y_pos = np.arange(len(letters))
    bar_h = 0.35

    colors_final = ["#10b981" if o["option_letter"] == dec["predicted_letter"] else "#94a3b8" for o in opts]
    ax_bar.barh(y_pos - bar_h / 2, final_sc, height=bar_h, color=colors_final, label="Final Calibrated Score (%)")
    ax_bar.barh(y_pos + bar_h / 2, logit_sc, height=bar_h, color="#3b82f6", alpha=0.80, label="Qwen2.5-VL Logit Prob (%)")

    for i, o in enumerate(opts):
        ax_bar.text(
            max(final_sc[i], logit_sc[i]) + 1.5, i,
            f"Final={final_sc[i]:.1f}% | Logit={logit_sc[i]:.1f}% ({o['verdict']})",
            va="center", fontsize=8.5, fontweight="bold", color="#111827"
        )

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([f"Option {l}" for l in letters], fontsize=9.5, fontweight="bold")
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 145)
    ax_bar.set_xlabel("Confidence Score (%)", fontsize=9.5)
    ax_bar.set_title("Per-Option Evidence & Logit Scoring (A / B / C / D)", fontsize=10.5, fontweight="bold")
    ax_bar.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax_bar.legend(loc="lower right", fontsize=8.2)

    # Panel 4 (Bottom Full Width): Legal Citations & Final Reasoning Summary Box
    ax_txt = fig.add_subplot(gs[1, :])
    ax_txt.axis("off")

    gt_line = ""
    if ev_gt:
        mark = "CORRECT" if ev_gt.get("is_correct_final_calibrated") else "INCORRECT"
        gt_line = f" | Ground-Truth: {ev_gt.get('ground_truth_answer')} [{mark}]"

    summary_lines = [
        f"QUESTION ({q_res['question_id']}): {q_res['question']}",
        f"FINAL PREDICTED ANSWER: {dec['predicted_answer']} (Confidence: {dec['calibrated_confidence']*100:.1f}%){gt_line}",
        "-" * 120,
        "TOP-3 PHASE 3 HYBRID GRAPH-RAG LEGAL EVIDENCE:",
    ]
    for r in rag_list:
        summary_lines.append(
            f"  * [RAG #{r['rank']}] {r['entity_id']} — {r['name']} "
            f"(RRF={r.get('rrf_graph_score')}, Cos={r.get('dense_cosine_sim')})"
        )
    summary_lines.append("-" * 120)
    summary_lines.append("PER-OPTION DECISION RATIONALES:")
    for o in opts:
        wrapped = textwrap.shorten(
            f"[{o['option_letter']} - {o['verdict']} ({o['final_calibrated_score']*100:.1f}%)]: {o['rationale']}",
            width=148,
            placeholder="...",
        )
        summary_lines.append("  " + wrapped)

    ax_txt.text(
        0.01, 0.96, "\n".join(summary_lines),
        transform=ax_txt.transAxes,
        va="top", ha="left",
        fontsize=9.0, family="DejaVu Sans",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.2),
    )

    fig.suptitle(
        f"[RoadBuddy AI - Phase 4 Multimodal VLM Reasoning] Video: {video_id} | {q_res['question_id']}",
        fontsize=12.0, fontweight="bold", y=0.98
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(safe_win_path(save_path), bbox_inches="tight")
    plt.close(fig)
