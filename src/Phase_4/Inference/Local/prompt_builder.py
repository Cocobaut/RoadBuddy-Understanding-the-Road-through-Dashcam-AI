"""
Phase 4 Prompt Builder & Structured Output Parser
=================================================
Constructs:
  1. The exact 4-Section Multimodal Legal Reasoning Prompt (aligned with Phase 4 SFT
     training while enriched with Phase 1/2/3 visual sign codes, high-res sign crops,
     and Top-5 Phase 3 Hybrid Graph-RAG legal provisions).
  2. The Zero-Drift Option-Logit Calibration Prompt (for extracting mathematically
     calibrated Softmax probabilities P(A), P(B), P(C), P(D) in a single forward pass).
  3. Robust Regex & Structural Parsers for `<suy_luận_pháp_lý>` and `<đáp_án>`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import config as cfg


SYSTEM_PROMPT_VI = (
    "Bạn là RoadBuddy AI — Hệ thống Trợ lý Pháp luật và An toàn Giao thông Đường bộ Việt Nam "
    "chuyên phân tích video từ camera hành trình (dashcam). "
    "Nhiệm vụ của bạn là quan sát kỹ các khung hình chính (Keyframes) từ Phase 2 cùng các ảnh phóng to biển báo (nếu có), "
    "kết hợp với các Điều khoản Pháp luật (Quy chuẩn QCVN 41:2019/BGTVT, Luật Trật tự An toàn Giao thông "
    "Đường bộ 2024, Nghị định 100/2019/NĐ-CP và Nghị định 168/2024/NĐ-CP) được truy xuất từ hệ thống "
    "Hybrid Graph-RAG ở Phase 3 để phân tích bằng chứng và chấm điểm cho từng phương án lựa chọn. "
    "Trong thẻ <suy_luận_pháp_lý>...</suy_luận_pháp_lý>, bạn BẮT BUỘC phải trình bày rõ 4 mục:\n"
    "  [1. Bằng chứng Khung hình & Thời gian]: Chỉ rõ giây thứ mấy (t = ...s) và Frame số mấy làm bằng chứng.\n"
    "  [2. Bằng chứng Pháp luật (Hybrid Graph-RAG)]: Trích dẫn mã điều khoản RAG tương ứng, điểm khớp RAG và nội dung quy định.\n"
    "  [3. Đánh giá & Chấm điểm từng phương án]: Chấm điểm tin cậy (thang 0.00 - 1.00) và giải thích lý do ĐÚNG/LOẠI cho từng phương án A, B, C, D.\n"
    "  [4. Kết luận]: Tổng hợp phương án có điểm bằng chứng cao nhất.\n"
    "Sau đó chốt đáp án cuối cùng trong thẻ <đáp_án>...</đáp_án>."
)

LOGIT_CALIBRATION_SYSTEM_PROMPT = (
    "Bạn là chuyên gia Luật Giao thông Đường bộ Việt Nam (QCVN 41:2019/BGTVT, Luật TTATGTĐB 2024, "
    "Nghị định 100/2019 & 168/2024). Hãy quan sát kỹ các khung hình chính (Keyframes), ảnh phóng to biển báo, "
    "và các điều khoản pháp luật từ Hybrid Graph-RAG, sau đó chọn DUY NHẤT một chữ cái phương án đúng nhất (A, B, C hoặc D)."
)


def extract_option_letter(choice_text: str, fallback_idx: int = 0) -> str:
    """Extracts 'A', 'B', 'C', or 'D' from a choice string."""
    s = str(choice_text).strip()
    m = re.match(r"^([A-D])\s*[\.\:\)]", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return chr(ord("A") + fallback_idx)


def collect_multimodal_images_for_question(
    q_rag: Dict[str, Any],
    q_grounding: Dict[str, Any],
    phase4_input_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Collects:
      - Up to MAX_KEYFRAMES_PER_QUESTION Phase 2 grounded keyframes (clean high-res RGB)
      - Up to MAX_ACTIVE_CROPS_PER_QUESTION high-res active sign crops linked to matched tracks
    Returns `(image_content_blocks, image_metadata_records)`.
    """
    q_id = str(q_rag["question_id"])
    image_blocks: List[Dict[str, Any]] = []
    image_meta: List[Dict[str, Any]] = []

    # 1. Phase 2 Grounded Keyframes (Top-K by S'_t)
    kf_list = q_grounding.get("top_k_keyframes", []) or q_rag.get("phase2_top_keyframes", [])
    for kf in kf_list[: cfg.MAX_KEYFRAMES_PER_QUESTION]:
        fname = Path(str(kf["keyframe_image_path"])).name
        local_kf = phase4_input_dir / "grounded_keyframes" / q_id / fname
        if local_kf.exists():
            image_blocks.append({
                "type": "image",
                "image": str(local_kf.resolve()),
                "min_pixels": cfg.MIN_PIXELS,
                "max_pixels": cfg.MAX_PIXELS,
            })
            image_meta.append({
                "image_role": f"phase2_keyframe_rank_{kf['rank']}",
                "rank": int(kf["rank"]),
                "frame_idx": int(kf["frame_idx"]),
                "timestamp_sec": round(float(kf["timestamp_sec"]), 4),
                "score_S_prime_t": round(float(kf.get("regularized_score_S_prime_t", 0.0)), 4),
                "relative_path": f"input/grounded_keyframes/{q_id}/{fname}",
                "absolute_path": str(local_kf.resolve()),
            })

    # 2. High-Res Active Sign Crops linked to matched Phase 1/2 tracks
    crops_dir = phase4_input_dir / "active_crops"
    if crops_dir.exists():
        matched_track_ids = {
            int(tr.get("track_id", -1))
            for tr in q_grounding.get("matched_phase1_tracks", [])
        }
        all_crops = sorted(crops_dir.glob("*.jpg"))
        prioritized_crops: List[Path] = []
        for cp in all_crops:
            m_tid = re.match(r"track_(\d+)_", cp.name)
            if m_tid and int(m_tid.group(1)) in matched_track_ids:
                prioritized_crops.append(cp)
        if not prioritized_crops:
            prioritized_crops = all_crops

        for cp in prioritized_crops[: cfg.MAX_ACTIVE_CROPS_PER_QUESTION]:
            image_blocks.append({
                "type": "image",
                "image": str(cp.resolve()),
                "min_pixels": 64 * 28 * 28,
                "max_pixels": cfg.CROP_MAX_PIXELS,
            })
            image_meta.append({
                "image_role": "high_res_sign_crop",
                "crop_name": cp.name,
                "relative_path": f"input/active_crops/{cp.name}",
                "absolute_path": str(cp.resolve()),
            })

    return image_blocks, image_meta


def build_phase4_user_prompt(
    q_rag: Dict[str, Any],
    q_grounding: Dict[str, Any],
    image_meta: List[Dict[str, Any]],
) -> str:
    """
    Formats the full Vietnamese Multimodal User Prompt combining:
      1. Phase 2 Grounded Keyframes & Active Visual Detections (Signs, Markings, Crops)
      2. Phase 3 Top-5 Hybrid Graph-RAG Legal Provisions
      3. Question & Multiple-Choice Options (A, B, C, D)
      4. 4-Section Structured Reasoning & Per-Option Scoring Requirement
    """
    question = str(q_rag["question"]).strip()
    choices = [str(c).strip() for c in q_rag.get("choices", [])]
    vis = q_rag.get("extracted_visual_signals") or {}
    rag_chunks = q_rag.get("retrieved_legal_chunks", [])[: cfg.TOP_K_RAG_FOR_PROMPT]

    # Describe attached images in exact order so Qwen2.5-VL knows which image is full frame vs zoomed crop
    img_desc_parts: List[str] = []
    for idx_i, im in enumerate(image_meta, start=1):
        if im["image_role"].startswith("phase2_keyframe"):
            img_desc_parts.append(
                f"Ảnh #{idx_i} (Keyframe Rank {im['rank']}): Frame #{im['frame_idx']} (t={im['timestamp_sec']:.2f}s)"
            )
        else:
            img_desc_parts.append(
                f"Ảnh #{idx_i} (Ảnh phóng to biển báo): {im.get('crop_name', 'sign_crop')}"
            )

    signs_str = ", ".join(vis.get("visual_sign_codes", [])) or "Quan sát trực tiếp trên khung hình"
    cats_str = ", ".join(vis.get("visual_sign_categories", [])) or "Theo khung hình"
    markings_str = ", ".join(vis.get("visual_markings", [])) or "Theo mặt đường"

    lines = [
        "### 1. KHUNG HÌNH TRỌNG TÂM TỪ VIDEO (PHASE 2 TEMPORAL GROUNDING KEYFRAMES)",
        f"- **Các hình ảnh đính kèm**: {', '.join(img_desc_parts)}",
        f"- **Tín hiệu thị giác nhận diện tại khung hình trọng tâm**: Biển báo=`{signs_str}` | Nhóm=`{cats_str}` | Vạch kẻ đường=`{markings_str}`",
        "",
        "### 2. CƠ SỞ PHÁP LÝ TRUY XUẤT TỪ HYBRID GRAPH-RAG (PHASE 3)",
    ]

    for c in rag_chunks:
        sc = c.get("scores") or {}
        cnt = c.get("content") or {}
        scope_text = str(cnt.get("legal_scope") or c.get("legal_scope") or "").strip()
        if len(scope_text) > 420:
            scope_text = scope_text[:417] + "..."
        arts = cnt.get("related_articles") or c.get("related_articles") or []
        arts_str = " | ".join(arts[:2])
        rrf_val = float(sc.get("final_rrf_graph_score", c.get("rrf_graph_score", 0.0)))
        cos_val = float(sc.get("dense_fused_cosine_sim", c.get("dense_cosine_sim", 0.0)))
        lines.append(
            f"- **[Tham chiếu #{c['rank']}] `{c['entity_id']}` ({c['name']})** "
            f"[Điểm Graph-RRF={rrf_val:.4f} | Cosine={cos_val:.4f}]: "
            f"{scope_text} *(Căn cứ: {arts_str})*"
        )

    lines.extend([
        "",
        "### 3. CÂU HỎI & CÁC LỰA CHỌN",
        f"**Câu hỏi**: {question}",
    ])
    if choices:
        lines.append("**Các lựa chọn**:")
        for ch in choices:
            lines.append(f"- {ch}")

    lines.extend([
        "",
        "### 4. YÊU CẦU ĐỊNH DẠNG SUY LUẬN & CHẤM ĐIỂM",
        "Hãy phân tích trong thẻ <suy_luận_pháp_lý> theo đúng 4 mục: "
        "[1. Bằng chứng Khung hình & Thời gian] (chỉ rõ giây thứ mấy và Frame nào), "
        "[2. Bằng chứng Pháp luật (Hybrid Graph-RAG)] (trích dẫn mã điều khoản RAG tương ứng), "
        "[3. Đánh giá & Chấm điểm từng phương án] (chấm điểm từ 0.00 đến 1.00 cho từng phương án và nêu lý do CHÍNH XÁC / LOẠI), "
        "[4. Kết luận], sau đó chốt phương án đúng nhất trong thẻ <đáp_án>.",
    ])
    return "\n".join(lines)


def build_logit_calibration_prompt(
    q_rag: Dict[str, Any],
    q_grounding: Dict[str, Any],
    image_meta: List[Dict[str, Any]],
) -> str:
    """
    Constructs a concise, high-signal prompt ending right before the option letter
    so Qwen2.5-VL outputs sharp, zero-drift next-token logits for 'A', 'B', 'C', 'D'.
    """
    question = str(q_rag["question"]).strip()
    choices = [str(c).strip() for c in q_rag.get("choices", [])]
    vis = q_rag.get("extracted_visual_signals") or {}
    rag_chunks = q_rag.get("retrieved_legal_chunks", [])[:4]

    signs_str = ", ".join(vis.get("visual_sign_codes", [])) or "Không có"
    markings_str = ", ".join(vis.get("visual_markings", [])) or "Không có"

    lines = [
        f"Biển báo nhận diện được trong khung hình: {signs_str}. Vạch kẻ đường: {markings_str}.",
        "Căn cứ pháp lý QCVN 41:2019 & Luật Giao thông Việt Nam liên quan:",
    ]
    for c in rag_chunks:
        cnt = c.get("content") or {}
        scope = str(cnt.get("legal_scope") or c.get("legal_scope") or "").strip()[:320]
        lines.append(f"- [{c['entity_id']} - {c['name']}]: {scope}")

    lines.append("")
    lines.append(f"Câu hỏi: {question}")
    for ch in choices:
        lines.append(ch)

    valid_letters = "/".join(extract_option_letter(ch, i) for i, ch in enumerate(choices))
    lines.append(f"Dựa vào hình ảnh và căn cứ pháp lý trên, chỉ trả lời bằng 1 chữ cái duy nhất ({valid_letters}). Đáp án đúng là: ")
    return "\n".join(lines)


def parse_vlm_cot_response(response_text: str, choices: List[str]) -> Dict[str, Any]:
    """
    Parses the VLM's generated 4-section CoT text to extract:
      - `<đáp_án>` raw string and option letter
      - Per-option scores mentioned in `[3. Đánh giá & Chấm điểm từng phương án]`
      - Temporal evidence timestamps cited (`t = ...s`, `Frame #...`)
      - RAG entity IDs cited
      - Format compliance booleans
    """
    valid_letters = [extract_option_letter(ch, i) for i, ch in enumerate(choices)]
    letter_to_choice = {extract_option_letter(ch, i): ch.strip() for i, ch in enumerate(choices)}

    # 1. Extract <đáp_án> tag
    ans_raw = ""
    pred_letter = ""
    m_tag = re.search(r"<đáp_án>\s*(.*?)(?:</đáp_án>|$)", response_text, flags=re.DOTALL | re.IGNORECASE)
    if m_tag:
        ans_raw = m_tag.group(1).strip()
        m_let = re.match(r"^([A-D])\b", ans_raw, flags=re.IGNORECASE)
        if m_let and m_let.group(1).upper() in valid_letters:
            pred_letter = m_let.group(1).upper()

    # 2. Extract per-option scores from Section [3. Đánh giá & Chấm điểm từng phương án]
    cot_scores: Dict[str, float] = {}
    cot_verdicts: Dict[str, str] = {}
    cot_rationales: Dict[str, str] = {}

    pattern_opt = re.compile(
        r"Phương án\s+([A-D])\b[^\n]*?\[Điểm:\s*([0-9]+\.[0-9]+)\s*/\s*1\.00\s*-\s*(CHÍNH XÁC|LOẠI)\]\s*(?:->|:)?\s*([^\n]*)",
        flags=re.IGNORECASE,
    )
    for m_opt in pattern_opt.finditer(response_text):
        let = m_opt.group(1).upper()
        if let in valid_letters:
            cot_scores[let] = float(m_opt.group(2))
            cot_verdicts[let] = m_opt.group(3).upper()
            cot_rationales[let] = m_opt.group(4).strip()

    # Fallback letter from CHÍNH XÁC verdict or Section 4 conclusion
    if not pred_letter:
        for let, v in cot_verdicts.items():
            if v == "CHÍNH XÁC":
                pred_letter = let
                break
    if not pred_letter:
        m_conc = re.search(r"phương án\s+([A-D])\s+đạt điểm", response_text, flags=re.IGNORECASE)
        if m_conc and m_conc.group(1).upper() in valid_letters:
            pred_letter = m_conc.group(1).upper()
    if not pred_letter and cot_scores:
        pred_letter = max(cot_scores.keys(), key=lambda k: cot_scores[k])

    # Extract cited timestamps & frames
    cited_timestamps = sorted(
        list({float(x) for x in re.findall(r"t\s*=\s*(\d+(?:\.\d+)?)s", response_text, flags=re.IGNORECASE)})
    )
    cited_frames = sorted(
        list({int(x) for x in re.findall(r"Frame\s*#(\d+)", response_text, flags=re.IGNORECASE)})
    )

    has_temporal = bool(cited_timestamps or cited_frames)
    has_rag = bool(re.search(r"\[RAG\s*#\d+\]|QCVN|Nghị định|Luật|P\.\d+|W\.\d+|R\.\d+|Vạch", response_text, flags=re.IGNORECASE))
    has_scoring = len(cot_scores) > 0

    return {
        "parsed_letter": pred_letter,
        "parsed_answer_text": letter_to_choice.get(pred_letter, ans_raw),
        "raw_answer_tag": ans_raw,
        "cot_option_scores": cot_scores,
        "cot_option_verdicts": cot_verdicts,
        "cot_option_rationales": cot_rationales,
        "cited_timestamps_sec": cited_timestamps,
        "cited_frame_indices": cited_frames,
        "compliance": {
            "has_temporal_evidence": has_temporal,
            "has_rag_citation": has_rag,
            "has_per_option_scoring": has_scoring,
            "has_answer_tag": bool(m_tag),
            "full_4_section_compliance": (has_temporal and has_rag and has_scoring and bool(m_tag)),
        },
    }
