# Phase 4 Inference — Shared Visualizer & Report Generator (`Visualize/`)

Thư mục trực quan hóa & xuất báo cáo **dùng chung** cho cả kết quả chạy từ `Local/` lẫn kết quả JSON tải về từ `Drive/` (Google Colab).

## Các file trong `Visualize/`

- [visualizer.py](file:///E:/AI%20Competition/Zalo_AIC_2025/RoadBuddy_AI/src/Phase_4/Inference/Visualize/visualizer.py): Thư viện dựng báo cáo Markdown tiếng Việt (`output/reports/<question_id>_decision_report.md`) và biểu đồ Decision Dashboard 3 khung (`output/visualizations/<question_id>_phase4_decision.png`). Tự động xử lý đường dẫn ảnh tương đối `video_dir / relative_path` nên tương thích 100% giữa Linux (Colab) và Windows (Local).
- [render_phase4_outputs.py](file:///E:/AI%20Competition/Zalo_AIC_2025/RoadBuddy_AI/src/Phase_4/Inference/Visualize/render_phase4_outputs.py): CLI chạy độc lập để vẽ lại toàn bộ báo cáo & dashboard từ các file `Dataset/Dataset_Inference/Phase_4/<video_id>/output/<video_id>_phase4_reasoning.json`.

## Cách chạy CLI vẽ lại báo cáo & dashboard

```powershell
# Render lại toàn bộ các video có trong Dataset/Dataset_Inference/Phase_4
python "src\Phase_4\Inference\Visualize\render_phase4_outputs.py"

# Hoặc chỉ định 1 video cụ thể
python "src\Phase_4\Inference\Visualize\render_phase4_outputs.py" --videos 0ad45230_447_clip_006_0031_0037_N
```
