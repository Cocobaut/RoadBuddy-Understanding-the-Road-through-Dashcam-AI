# Phase 2 Inference: Keyframe Selection & Temporal Grounding

Pipeline suy luận (Inference) cho **Phase 2: Keyframe Selection & Temporal Grounding** sử dụng mô hình **SigLIP 2 (`google/siglip2-base-patch16-224`)** đã được fine-tune trên bộ dữ liệu giao thông Việt Nam (`src/Phase_2/Train/outputs/checkpoint/siglip2_best_hf`).

---

## 1. Kiến trúc hoạt động (Theo Specification Section 3)

1. **Cross-Modal Embedding ($S_t$)**:
   - Mã hóa câu hỏi + các lựa chọn trả lời thành vector ngữ nghĩa $e_Q = \text{Embed}_{\text{text}}(Q)$.
   - Mã hóa toàn bộ các khung hình đã trích xuất ở Phase 1 ($F_t$) thành $e_{F_t} = \text{Embed}_{\text{img}}(F_t)$ và các ảnh crop biển báo/đèn tín hiệu chất lượng cao từ Phase 1 Step 3/4.
   - Tính điểm tương đồng ngữ nghĩa đa phương thức:
     $$S_t = \cos(e_Q, e_{F_t})$$

2. **Temporal Prior Regularization ($S'_t$)**:
   - Trích xuất thời điểm sự kiện neo $t_{\text{event}}$ từ kết quả nhận diện của Phase 1 (biển báo nguy hiểm, biển báo cấm, biển hiệu lệnh, vạch người đi bộ qua đường, vạch phân làn...) tương ứng với mục tiêu ngữ nghĩa của câu hỏi.
   - Điều chuẩn điểm số theo hàm suy giảm chuẩn Gauss (Gaussian decay):
     $$S'_t = S_t \cdot \exp\left(-\frac{(t - t_{\text{event}})^2}{2\sigma^2}\right)$$

3. **Top-K Keyframe & High-Res Crop Extraction**:
   - Chọn **Top-4 keyframes** có điểm $S'_t$ cao nhất kết hợp **Temporal NMS** ($\Delta t \ge 0.35\text{s}$) để tránh trùng lặp khung hình liên tiếp.
   - Xuất ảnh keyframe gốc độ phân giải cao, ảnh keyframe có vẽ Bounding Box của Phase 1, các ảnh crop biển báo liên quan, và biểu đồ trực quan hóa đường cong $S_t$ vs $S'_t$.

---

## 2. Cấu trúc thư mục đầu ra (`Dataset/Dataset_Inference/Phase_2`)

Mỗi video có một thư mục riêng mang tên `<video_id>`, bên trong gồm đúng 2 thư mục con `input/` và `outputs/`:

```text
Dataset/Dataset_Inference/Phase_2/
└── <video_id>/
    ├── input/
    │   ├── <video_id>.mp4                      # Video gốc
    │   ├── <video_id>_phase1_scenes.json       # Kết quả Scene-level JSON từ Phase 1 (Step 5)
    │   ├── <video_id>_phase1_tracks.json       # Kết quả nhận diện Track biển báo từ Phase 1 (Step 4)
    │   └── <video_id>_questions.json           # Danh sách câu hỏi & đáp án tương ứng từ train.json
    └── outputs/
        ├── <video_id>_phase2_grounding.json    # Kết quả Temporal Grounding đầy đủ (S_t, S'_t, Top-4 keyframes, metrics)
        ├── crops/                              # Ảnh crop độ phân giải cao của các biển báo trong video
        ├── keyframes/
        │   └── <question_id>/                  # Top-4 keyframes (bản gốc & bản vẽ bbox) cho từng câu hỏi
        └── visualizations/
            └── <question_id>_temporal_grounding.png  # Dashboard đường cong S_t, S'_t và Top-4 keyframes
```

---

## 3. Câu lệnh chạy Inference

```powershell
python "src\Phase_2\Inference\run_phase2_inference.py" --videos 0ad45230_447_clip_006_0031_0037_N 00af5b3a_305_clip_003_0012_0018_N 00b9d4a3_129_clip_002_0009_0015_N
```
