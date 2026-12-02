# Phase 4 Inference — Local Machine (`Local/`)

Bộ script chạy **Phase 4 Inference trực tiếp trên máy cục bộ** (`E:\AI Competition\Zalo_AIC_2025\RoadBuddy_AI`), dùng chung module trực quan hóa từ `../Visualize/visualizer.py`.

## Các file trong `Local/`

- [config.py](file:///E:/AI%20Competition/Zalo_AIC_2025/RoadBuddy_AI/src/Phase_4/Inference/Local/config.py): Cấu hình đường dẫn cục bộ (`PROJECT_ROOT = RoadBuddy_AI`), checkpoint cục bộ & trọng số Dual-Scoring.
- [prompt_builder.py](file:///E:/AI%20Competition/Zalo_AIC_2025/RoadBuddy_AI/src/Phase_4/Inference/Local/prompt_builder.py): Multi-Image Zoom-In Fusion (Keyframes + High-Res Sign Crops) & Prompt CoT 4 mục.
- [vlm_reasoner.py](file:///E:/AI%20Competition/Zalo_AIC_2025/RoadBuddy_AI/src/Phase_4/Inference/Local/vlm_reasoner.py): Engine `Qwen/Qwen2.5-VL-7B-Instruct` hỗ trợ GPU $\ge 8\text{ GB}$ VRAM hoặc Laptop VRAM thấp (`--allow-cpu-offload`).
- [run_phase4_inference.py](file:///E:/AI%20Competition/Zalo_AIC_2025/RoadBuddy_AI/src/Phase_4/Inference/Local/run_phase4_inference.py): Script CLI chính (tự gọi `Visualize/visualizer.py` để xuất `.md` và `.png`).

## Lệnh chạy nhanh

```powershell
# 1. Chỉ đóng gói thư mục input/ cho từng video (nhanh, không tải 7B model)
python "src\Phase_4\Inference\Local\run_phase4_inference.py" --prepare-inputs-only

# 2. Chạy đầy đủ trên máy có GPU >= 8 GB VRAM
python "src\Phase_4\Inference\Local\run_phase4_inference.py"

# 3. Chạy trên Laptop 4 GB VRAM (Hybrid GPU + CPU Offload)
python "src\Phase_4\Inference\Local\run_phase4_inference.py" --allow-cpu-offload --fast-logit-only
```
