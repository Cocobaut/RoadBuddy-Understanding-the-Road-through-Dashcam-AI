# Phase 4 Inference: Multimodal VLM (`Qwen2.5-VL-7B`) Legal Reasoning & QA

Thư mục `src/Phase_4/Inference/` được chia gọn thành **3 thư mục theo đúng chức năng**:

| Thư mục | Vai trò | Nội dung chính |
| :--- | :--- | :--- |
| **`Drive/`** *(Khuyên dùng)* | Chạy tối ưu trên **Google Colab (T4 Free 15 GB / L4)** + **Google Drive** | Script [package_video_inputs_for_drive.py](file:///E:/AI%20Competition/Zalo_AIC_2025/RoadBuddy_AI/src/Phase_4/Inference/Drive/package_video_inputs_for_drive.py) kiểm tra & nén gọn Phase 1+2+3 theo tên video + Notebook 1-file [run_phase4_inference_colab.ipynb](file:///E:/AI%20Competition/Zalo_AIC_2025/RoadBuddy_AI/src/Phase_4/Inference/Drive/run_phase4_inference_colab.ipynb) |
| **`Local/`** | Chạy trực tiếp trên **máy cục bộ** (Windows / Linux) | `config.py`, `prompt_builder.py`, `vlm_reasoner.py`, [run_phase4_inference.py](file:///E:/AI%20Competition/Zalo_AIC_2025/RoadBuddy_AI/src/Phase_4/Inference/Local/run_phase4_inference.py) (import chung visualizer từ `Visualize/`) |
| **`Visualize/`** | Module **trực quan hóa & xuất báo cáo dùng chung** | [visualizer.py](file:///E:/AI%20Competition/Zalo_AIC_2025/RoadBuddy_AI/src/Phase_4/Inference/Visualize/visualizer.py) & CLI độc lập [render_phase4_outputs.py](file:///E:/AI%20Competition/Zalo_AIC_2025/RoadBuddy_AI/src/Phase_4/Inference/Visualize/render_phase4_outputs.py) — vẽ lại toàn bộ `.md` và `.png` từ file JSON của cả `Local/` lẫn `Drive/` |

---

## Cấu trúc thư mục đầu ra chung (`Dataset/Dataset_Inference/Phase_4`)

```text
Dataset/Dataset_Inference/Phase_4/
└── <video_id>/
    ├── input/                                      # Đầu vào đóng gói từ Phase 2 & Phase 3
    └── output/                                     # Kết quả suy luận từ Phase 4 (Qwen2.5-VL)
        ├── <video_id>_phase4_reasoning.json        # JSON tổng hợp đáp án, xác suất A/B/C/D, mốc giây & RAG
        ├── reports/<question_id>_decision_report.md
        └── visualizations/<question_id>_phase4_decision.png
```
