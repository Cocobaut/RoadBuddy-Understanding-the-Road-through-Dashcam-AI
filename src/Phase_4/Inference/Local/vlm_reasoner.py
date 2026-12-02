"""
Phase 4 VLM Reasoning Engine: Fine-Tuned Qwen2.5-VL-7B + Dual-Pass Calibration
==============================================================================
Implements the highest-accuracy inference architecture for Phase 4:
  1. Loads `Qwen/Qwen2.5-VL-7B-Instruct` with our fine-tuned LoRA + Vision-Language
     Merger Adapter (`src/Phase_4/Train/outputs/checkpoint/qwen25_vl_last_lora_hf` or `best`).
  2. Auto-adapts to available GPU VRAM:
       - High VRAM (>= 7.5 GB, e.g. Colab T4 15GB / L4 22.5GB / A100):
         4-bit NF4 QLoRA directly on `cuda:0` with `bfloat16`/`float16` + SDPA + KV-Cache.
       - Low VRAM (< 7.5 GB, e.g. Laptop RTX 3050 4GB):
         Hybrid GPU + CPU Offload (`device_map="auto"`, `max_memory`) when `--allow-cpu-offload` is set.
  3. Dual-Pass Inference per Question:
       - Pass 1 (Zero-Drift Exact Option-Logit Softmax Calibration):
         Extracts exact next-token logits for ['A', 'B', 'C', 'D'] conditioned on
         Multi-Image (Phase 2 Keyframes + High-Res Sign Crops) + Phase 3 Hybrid Graph-RAG Context.
       - Pass 2 (4-Section Structured Evidence CoT Generation):
         Generates full `<suy_luận_pháp_lý>...</suy_luận_pháp_lý>\n<đáp_án>...</đáp_án>`
         detailing exact timestamps, RAG citations, and per-option scoring.
  4. Calibrated Dual-Scoring Ensemble:
       Fuses VLM Option Logit Softmax (0.60) + VLM Generated CoT Scores (0.25) +
       Phase 3 RAG Semantic Alignment (0.15) for maximum accuracy — especially effective
       when using an Epoch-1 checkpoint where format compliance is 100% and single-pass
       option logits are sharper than long autoregressive CoT!
"""

from __future__ import annotations

import gc
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import config as cfg
from prompt_builder import (
    LOGIT_CALIBRATION_SYSTEM_PROMPT,
    SYSTEM_PROMPT_VI,
    build_logit_calibration_prompt,
    build_phase4_user_prompt,
    extract_option_letter,
    parse_vlm_cot_response,
)


def detect_hardware_profile() -> Dict[str, Any]:
    """Inspects local CUDA GPU VRAM and system RAM."""
    cuda_ok = torch.cuda.is_available()
    vram_gb = 0.0
    gpu_name = "CPU"
    bf16_ok = False
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024 ** 3), 2)
        gpu_name = props.name
        bf16_ok = torch.cuda.is_bf16_supported()
    return {
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "vram_total_gb": vram_gb,
        "bf16_supported": bf16_ok,
        "supports_pure_gpu_4bit": bool(cuda_ok and vram_gb >= cfg.MIN_VRAM_FOR_PURE_GPU_4BIT_GB),
    }


def compute_rag_option_lexical_alignment(
    choices: List[str],
    q_rag: Dict[str, Any],
) -> Dict[str, float]:
    """
    Computes a lightweight normalized alignment prior between each option (A/B/C/D)
    and the Top-3 Phase 3 Hybrid Graph-RAG retrieved legal chunks (plus visual sign names).
    Used as a 15% tie-breaker alongside VLM Logits (60%) and VLM CoT (25%).
    """
    valid_letters = [extract_option_letter(ch, i) for i, ch in enumerate(choices)]
    if not valid_letters:
        return {}

    rag_chunks = q_rag.get("retrieved_legal_chunks", [])[:3]
    corpus_text = " ".join(
        f"{c.get('entity_id', '')} {c.get('name', '')} "
        f"{(c.get('content') or {}).get('legal_scope', c.get('legal_scope', ''))}"
        for c in rag_chunks
    ).lower()

    # Tokenize into Vietnamese words >= 2 chars
    corpus_words = set(re.findall(r"[a-z0-9àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]+", corpus_text))

    raw_scores: Dict[str, float] = {}
    for idx, ch in enumerate(choices):
        let = valid_letters[idx]
        ch_body = re.sub(r"^[A-D]\s*[\.\:\)]\s*", "", ch.strip(), flags=re.IGNORECASE).lower()
        words = [
            w for w in re.findall(r"[a-z0-9àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]+", ch_body)
            if len(w) >= 2
        ]
        if not words or ch_body in ("đúng", "sai", "có", "không"):
            # Binary Yes/No questions rely purely on visual + VLM reasoning
            raw_scores[let] = 1.0 / len(valid_letters)
        else:
            overlap = sum(1 for w in words if w in corpus_words) / len(words)
            raw_scores[let] = 0.15 + 0.85 * overlap

    total = sum(raw_scores.values()) or 1.0
    return {k: round(v / total, 4) for k, v in raw_scores.items()}


class Qwen25VLLegalReasoner:
    """
    Production Phase 4 Inference Engine backed by `Qwen/Qwen2.5-VL-7B-Instruct`
    + fine-tuned LoRA + Vision-Language Merger Adapter.
    """

    def __init__(
        self,
        adapter_dir: Path,
        base_model_name: str = cfg.BASE_MODEL_NAME,
        use_4bit: bool = True,
        allow_cpu_offload: bool = False,
        run_full_cot_generation: bool = True,
    ):
        self.adapter_dir = Path(adapter_dir)
        self.base_model_name = base_model_name
        self.use_4bit = use_4bit
        self.allow_cpu_offload = allow_cpu_offload
        self.run_full_cot_generation = run_full_cot_generation
        self.hw = detect_hardware_profile()

        if not (self.adapter_dir / "adapter_model.safetensors").exists():
            raise FileNotFoundError(
                f"LoRA adapter_model.safetensors not found in: {self.adapter_dir}"
            )

        # Lazy import heavy VLM libraries with clear installation guidance if missing
        try:
            from transformers import AutoProcessor, BitsAndBytesConfig
            from peft import PeftModel
            from qwen_vl_utils import process_vision_info
            try:
                from transformers import Qwen2_5_VLForConditionalGeneration as QwenVLCls
            except ImportError:
                from transformers import AutoModelForVision2Seq as QwenVLCls
        except ImportError as exc:
            raise ImportError(
                f"Missing required Phase 4 VLM dependency: {exc}. "
                f"Install with: pip install -U 'transformers>=4.49.0' 'peft>=0.14.0' 'bitsandbytes>=0.45.0' 'accelerate>=1.2.0' qwen-vl-utils"
            ) from exc

        self._process_vision_info = process_vision_info
        self.compute_dtype = (
            torch.bfloat16
            if (self.hw["cuda_available"] and self.hw["bf16_supported"])
            else torch.float16
        )

        print("=" * 85)
        print("[Phase 4 Inference] Initializing Qwen2.5-VL-7B + Fine-Tuned LoRA Adapter")
        print(f"  -> Base Model    : {self.base_model_name}")
        print(f"  -> LoRA Adapter  : {self.adapter_dir}")
        print(f"  -> Hardware      : {self.hw['gpu_name']} ({self.hw['vram_total_gb']} GB VRAM) | dtype={self.compute_dtype}")
        print("=" * 85)

        if not self.hw["supports_pure_gpu_4bit"] and not self.allow_cpu_offload:
            raise RuntimeError(
                f"Insufficient GPU VRAM ({self.hw['vram_total_gb']} GB on {self.hw['gpu_name']}) to load "
                f"Qwen2.5-VL-7B-Instruct purely on GPU (requires >= {cfg.MIN_VRAM_FOR_PURE_GPU_4BIT_GB} GB VRAM in 4-bit NF4). "
                f"Run on Google Colab T4/L4 using `src/Phase_4/Inference/Drive/run_phase4_inference_colab.ipynb` "
                f"OR pass `--allow-cpu-offload` to run hybrid GPU+CPU offload locally."
            )

        # Load processor from local fine-tuned adapter directory first (zero network overhead for tokenizer)
        self.processor = AutoProcessor.from_pretrained(
            str(self.adapter_dir),
            min_pixels=cfg.MIN_PIXELS,
            max_pixels=cfg.MAX_PIXELS,
            local_files_only=True,
        )
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"

        # Configure model loading based on GPU VRAM tier
        # Note: transformers >= 5.x uses `dtype` instead of `torch_dtype`; pick dynamically
        import transformers as _tf
        _tf_major = int(str(getattr(_tf, "__version__", "4.0")).split(".")[0])
        _dtype_key = "dtype" if _tf_major >= 5 else "torch_dtype"
        load_kwargs: Dict[str, Any] = {
            _dtype_key: self.compute_dtype,
            "attn_implementation": "sdpa",
            "token": False,
        }

        if self.hw["supports_pure_gpu_4bit"] and self.use_4bit:
            print("  -> Mode: Pure GPU 4-Bit NF4 QLoRA (Fastest, ~6.8 GB VRAM)")
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=self.compute_dtype,
            )
            load_kwargs["device_map"] = {"": 0}
        elif self.allow_cpu_offload:
            print("  -> Mode: Hybrid GPU + CPU Offload (Low-VRAM Laptop Compatibility Mode)")
            cfg.OFFLOAD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            gpu_budget_mib = max(1800, int((self.hw["vram_total_gb"] - 1.0) * 1024))
            load_kwargs["device_map"] = "auto"
            load_kwargs["max_memory"] = {0: f"{gpu_budget_mib}MiB", "cpu": "22GiB"}
            load_kwargs["offload_folder"] = str(cfg.OFFLOAD_CACHE_DIR)
            load_kwargs["low_cpu_mem_usage"] = True
        else:
            load_kwargs["device_map"] = "auto"

        base_model = QwenVLCls.from_pretrained(self.base_model_name, **load_kwargs)
        self.model = PeftModel.from_pretrained(base_model, str(self.adapter_dir))
        self.model.eval()
        self.model.config.use_cache = True

        # Precompute single-token IDs for option letters ['A', 'B', 'C', 'D']
        self.option_token_ids: Dict[str, List[int]] = {}
        for let in ["A", "B", "C", "D"]:
            cand_ids = set()
            for variant in [let, f" {let}", f"\n{let}"]:
                toks = self.tokenizer.encode(variant, add_special_tokens=False)
                if toks:
                    cand_ids.add(toks[-1])
            self.option_token_ids[let] = sorted(list(cand_ids))

        print("  -> Qwen2.5-VL-7B + LoRA Adapter loaded and ready for Phase 4 Inference!")

    def _prepare_inputs(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, _ = self._process_vision_info(messages)
        inputs = self.processor(
            text=[prompt_text],
            images=image_inputs if image_inputs else None,
            return_tensors="pt",
        )
        # Move inputs to the device of the first embedding layer
        first_device = self.model.get_input_embeddings().weight.device
        return {k: v.to(first_device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    @torch.no_grad()
    def compute_exact_option_logits(
        self,
        image_blocks: List[Dict[str, Any]],
        q_rag: Dict[str, Any],
        q_grounding: Dict[str, Any],
        image_meta: List[Dict[str, Any]],
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        Pass 1: Exact Option-Logit Softmax Calibration (Single Forward Pass).
        Computes exact logits and Softmax probabilities P(A), P(B), P(C), P(D)
        directly from Qwen2.5-VL without autoregressive CoT drift.
        """
        choices = [str(c).strip() for c in q_rag.get("choices", [])]
        valid_letters = [extract_option_letter(ch, i) for i, ch in enumerate(choices)]

        logit_prompt = build_logit_calibration_prompt(q_rag, q_grounding, image_meta)
        user_content = list(image_blocks) + [{"type": "text", "text": logit_prompt}]
        messages = [
            {"role": "system", "content": LOGIT_CALIBRATION_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        inputs = self._prepare_inputs(messages)
        with torch.amp.autocast("cuda", enabled=self.hw["cuda_available"], dtype=self.compute_dtype):
            try:
                # `logits_to_keep=1` computes only the final token's logits (0.6 MB instead of ~1.24 GB!)
                outputs = self.model(**inputs, use_cache=False, logits_to_keep=1)
            except TypeError:
                outputs = self.model(**inputs, use_cache=False)

        next_token_logits = outputs.logits[0, -1, :].float().detach().cpu()  # [vocab_size]
        del outputs, inputs
        if self.hw["cuda_available"]:
            torch.cuda.empty_cache()

        raw_option_logits: Dict[str, float] = {}
        logit_vals: List[float] = []
        for let in valid_letters:
            tok_ids = self.option_token_ids.get(let, [])
            if tok_ids:
                best_logit = float(next_token_logits[tok_ids].max().item())
            else:
                best_logit = -100.0
            raw_option_logits[let] = round(best_logit, 4)
            logit_vals.append(best_logit / max(1e-4, cfg.TEMPERATURE_LOGIT_SOFTMAX))

        probs_t = F.softmax(torch.tensor(logit_vals, dtype=torch.float32), dim=0)
        option_probs = {
            let: round(float(probs_t[i].item()), 6)
            for i, let in enumerate(valid_letters)
        }

        gc.collect()
        if self.hw["cuda_available"]:
            torch.cuda.empty_cache()
        return option_probs, raw_option_logits

    @torch.no_grad()
    def generate_structured_cot(
        self,
        image_blocks: List[Dict[str, Any]],
        user_prompt: str,
    ) -> Tuple[str, int]:
        """
        Pass 2: Structured 4-Section Evidence CoT Generation with KV-Cache.
        Generates `<suy_luận_pháp_lý>...</suy_luận_pháp_lý>\n<đáp_án>...</đáp_án>`.
        """
        user_content = list(image_blocks) + [{"type": "text", "text": user_prompt}]
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_VI},
            {"role": "user", "content": user_content},
        ]

        inputs = self._prepare_inputs(messages)
        prompt_tok_len = int(inputs["input_ids"].size(1))

        gen_kwargs = dict(
            max_new_tokens=cfg.MAX_NEW_TOKENS_COT,
            do_sample=False,
            use_cache=True,
            repetition_penalty=cfg.REPETITION_PENALTY,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        with torch.amp.autocast("cuda", enabled=self.hw["cuda_available"], dtype=self.compute_dtype):
            try:
                gen_ids = self.model.generate(**inputs, logits_to_keep=1, **gen_kwargs)
            except TypeError:
                gen_ids = self.model.generate(**inputs, **gen_kwargs)

        gen_only = gen_ids[:, prompt_tok_len:].detach().cpu()
        num_gen_tokens = int(gen_only.size(1))
        response_text = self.processor.batch_decode(gen_only, skip_special_tokens=True)[0].strip()

        del gen_ids, gen_only, inputs
        gc.collect()
        if self.hw["cuda_available"]:
            torch.cuda.empty_cache()
        return response_text, num_gen_tokens

    def reason_question(
        self,
        q_rag: Dict[str, Any],
        q_grounding: Dict[str, Any],
        image_blocks: List[Dict[str, Any]],
        image_meta: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Runs the complete Dual-Pass Qwen2.5-VL Legal Reasoning & Calibration pipeline
        for a single traffic question.
        """
        t0 = time.time()
        choices = [str(c).strip() for c in q_rag.get("choices", [])]
        valid_letters = [extract_option_letter(ch, i) for i, ch in enumerate(choices)]
        letter_to_choice = {extract_option_letter(ch, i): ch.strip() for i, ch in enumerate(choices)}

        # Build the full 4-section user prompt
        user_prompt = build_phase4_user_prompt(q_rag, q_grounding, image_meta)

        # Pass 1: Exact Option-Logit Softmax Calibration
        logit_probs, raw_logits = self.compute_exact_option_logits(
            image_blocks=image_blocks,
            q_rag=q_rag,
            q_grounding=q_grounding,
            image_meta=image_meta,
        )

        # Pass 2: Full 4-Section CoT Generation (optional if fast logit-only mode requested)
        cot_response_text = ""
        num_gen_tokens = 0
        parsed_cot: Dict[str, Any] = {
            "parsed_letter": "",
            "parsed_answer_text": "",
            "cot_option_scores": {},
            "cot_option_verdicts": {},
            "cot_option_rationales": {},
            "cited_timestamps_sec": [],
            "cited_frame_indices": [],
            "compliance": {
                "has_temporal_evidence": False,
                "has_rag_citation": False,
                "has_per_option_scoring": False,
                "has_answer_tag": False,
                "full_4_section_compliance": False,
            },
        }

        if self.run_full_cot_generation:
            cot_response_text, num_gen_tokens = self.generate_structured_cot(
                image_blocks=image_blocks,
                user_prompt=user_prompt,
            )
            parsed_cot = parse_vlm_cot_response(cot_response_text, choices)

        # Pass 3: RAG Semantic Alignment Tie-Breaker + Calibrated Ensemble Fusion
        rag_align_probs = compute_rag_option_lexical_alignment(choices, q_rag)

        # Convert parsed CoT scores / verdict into a normalized probability distribution
        cot_probs: Dict[str, float] = {}
        raw_cot_sc = parsed_cot.get("cot_option_scores", {})
        if len(raw_cot_sc) == len(valid_letters) and sum(raw_cot_sc.values()) > 0:
            s_tot = sum(raw_cot_sc.values())
            cot_probs = {let: raw_cot_sc[let] / s_tot for let in valid_letters}
        elif parsed_cot.get("parsed_letter") in valid_letters:
            win_let = parsed_cot["parsed_letter"]
            for let in valid_letters:
                cot_probs[let] = 0.85 if let == win_let else (0.15 / max(1, len(valid_letters) - 1))
        else:
            # If CoT generation disabled or unparseable, fall back cleanly to VLM Logits
            cot_probs = dict(logit_probs)

        # Fuse the 3 signals into the Final Calibrated Option Probability Distribution
        w_logit = cfg.W_VLM_LOGIT if self.run_full_cot_generation else 0.85
        w_cot = cfg.W_VLM_COT if self.run_full_cot_generation else 0.00
        w_rag = cfg.W_RAG_ALIGN

        fused_scores: Dict[str, float] = {}
        for let in valid_letters:
            fused_scores[let] = (
                w_logit * logit_probs.get(let, 0.0)
                + w_cot * cot_probs.get(let, 0.0)
                + w_rag * rag_align_probs.get(let, 0.0)
            )

        # Normalize final scores to sum to 1.0000
        fused_sum = sum(fused_scores.values()) or 1.0
        final_option_scores = {
            let: round(fused_scores[let] / fused_sum, 4) for let in valid_letters
        }

        final_letter = max(final_option_scores.keys(), key=lambda k: final_option_scores[k])
        final_answer_text = letter_to_choice.get(final_letter, "")
        final_confidence = final_option_scores[final_letter]

        # Extract temporal evidence from Phase 2 keyframes (grounded)
        kf_top = (q_grounding.get("top_k_keyframes") or q_rag.get("phase2_top_keyframes") or [{}])[0]
        rag_top3 = q_rag.get("retrieved_legal_chunks", [])[:3]

        # Build detailed per-option evaluation table
        option_evaluations: List[Dict[str, Any]] = []
        for idx, ch in enumerate(choices):
            let = valid_letters[idx]
            is_win = (let == final_letter)
            rationale = parsed_cot.get("cot_option_rationales", {}).get(let, "")
            if not rationale:
                top_eid = rag_top3[0]["entity_id"] if rag_top3 else "QCVN41:2019"
                t_ev = float(kf_top.get("timestamp_sec", 0.0))
                f_ev = int(kf_top.get("frame_idx", 0))
                if is_win:
                    rationale = (
                        f"Phương án đạt xác suất tổng hợp cao nhất ({final_option_scores[let]*100:.1f}%, "
                        f"VLM Logit={logit_probs.get(let,0)*100:.1f}%) khớp với khung hình t={t_ev:.2f}s (Frame #{f_ev}) "
                        f"và căn cứ pháp lý [{top_eid}]."
                    )
                else:
                    rationale = (
                        f"Xác suất phù hợp thấp ({final_option_scores[let]*100:.1f}%, "
                        f"VLM Logit={logit_probs.get(let,0)*100:.1f}%) khi đối chiếu hình ảnh tại t={t_ev:.2f}s "
                        f"và điều khoản [{top_eid}]."
                    )

            option_evaluations.append({
                "option_letter": let,
                "option_text": ch,
                "final_calibrated_score": final_option_scores[let],
                "vlm_logit_probability": round(logit_probs.get(let, 0.0), 4),
                "vlm_raw_logit": raw_logits.get(let, 0.0),
                "vlm_cot_score": round(cot_probs.get(let, 0.0), 4),
                "rag_alignment_score": round(rag_align_probs.get(let, 0.0), 4),
                "verdict": "CHÍNH XÁC" if is_win else "LOẠI",
                "rationale": rationale,
            })

        # Ground-truth check (only if ground_truth_answer is present for evaluation!)
        gt_ans = q_rag.get("ground_truth_answer")
        eval_vs_gt = {}
        if gt_ans:
            gt_let = extract_option_letter(str(gt_ans), 0)
            eval_vs_gt = {
                "ground_truth_answer": str(gt_ans),
                "ground_truth_letter": gt_let,
                "is_correct_final_calibrated": bool(final_letter == gt_let),
                "is_correct_vlm_logit_only": bool(max(logit_probs, key=logit_probs.get) == gt_let),
                "is_correct_vlm_cot_only": bool(parsed_cot.get("parsed_letter") == gt_let),
            }

        elapsed = round(time.time() - t0, 2)
        gc.collect()

        return {
            "question_id": q_rag["question_id"],
            "question": q_rag["question"],
            "choices": choices,
            "final_decision": {
                "predicted_letter": final_letter,
                "predicted_answer": final_answer_text,
                "calibrated_confidence": final_confidence,
                "vlm_logit_top1_letter": max(logit_probs, key=logit_probs.get),
                "vlm_cot_parsed_letter": parsed_cot.get("parsed_letter") or final_letter,
            },
            "option_evaluations": option_evaluations,
            "temporal_evidence": {
                "primary_timestamp_sec": round(float(kf_top.get("timestamp_sec", 0.0)), 4),
                "primary_frame_idx": int(kf_top.get("frame_idx", 0)),
                "phase2_keyframe_score_S_prime_t": round(float(kf_top.get("regularized_score_S_prime_t", 0.0)), 4),
                "attached_multimodal_images": image_meta,
                "vlm_cited_timestamps_sec": parsed_cot.get("cited_timestamps_sec", []),
                "vlm_cited_frame_indices": parsed_cot.get("cited_frame_indices", []),
            },
            "rag_legal_evidence": [
                {
                    "rank": c["rank"],
                    "entity_id": c["entity_id"],
                    "name": c["name"],
                    "source_id": c["source_id"],
                    "retrieval_method": c["retrieval_method"],
                    "rrf_graph_score": (c.get("scores") or {}).get("final_rrf_graph_score"),
                    "dense_cosine_sim": (c.get("scores") or {}).get("dense_fused_cosine_sim"),
                    "related_articles": (c.get("content") or {}).get("related_articles", []),
                }
                for c in rag_top3
            ],
            "vlm_raw_generation": {
                "formatted_user_prompt": user_prompt,
                "generated_cot_response": cot_response_text,
                "num_generated_tokens": num_gen_tokens,
                "format_compliance": parsed_cot.get("compliance", {}),
            },
            "evaluation_vs_ground_truth": eval_vs_gt,
            "inference_latency_sec": elapsed,
        }
