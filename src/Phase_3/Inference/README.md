# Phase 3 Inference: Hybrid Graph-RAG Legal Retrieval

Pipeline suy luận (Inference) cho **Phase 3: Knowledge Base RAG & Legal Graph Retrieval**, nhận đầu vào liên hợp từ **Phase 1** (nhận diện biển báo, đèn, vạch kẻ mặt đường) và **Phase 2** (Temporal Grounding & Top-K Keyframes) để truy xuất điều khoản pháp luật giao thông đường bộ Việt Nam từ cơ sở dữ liệu **Hybrid Graph-RAG** (`src/Phase_3/Train/outputs/`).

---

## 1. Kiến trúc 3 tầng truy xuất (3-Stage Hybrid Graph-RAG)

1. **Stage 1 — Direct Visual Entity Pinning ($O(1)$ Exact Lookup)**:
   - Tự động trích xuất mã biển báo (`W.207`, `P.130`, `P.131a`, `P.102`, `R.302a`...), nhóm biển báo và loại vạch kẻ đường (`pedestrian_crossing`, `white_dashed_lane_line`, `arrow_straight_or_right`...) xuất hiện trong các **Top-K Keyframes** mà Phase 2 đã định vị.
   - Ghim trực tiếp (Pinning) các thực thể thị giác này vào tập ứng viên thông qua bảng băm `code_to_node_ids` và `class_to_node_ids`.

2. **Stage 2 — Hybrid BM25Okapi Sparse + Multi-View Dense Vector RRF**:
   - Tạo truy vấn tổng hợp (**Composite RAG Query**) kết hợp: `Câu hỏi` + `Các lựa chọn A/B/C/D` + `Mã biển báo Phase 1/2` + `Vạch kẻ đường Phase 1/2` + `Chữ OCR`.
   - **BM25Okapi Đa trường**: Chấm điểm khớp từ khóa chính xác trên 4,132 thuật ngữ pháp lý tiếng Việt.
   - **Multi-View Dense Vector (`intfloat/multilingual-e5-base`, 768-D)**: Mã hóa truy vấn thành vector chuẩn hóa $L_2$ kích thước `[768]` và tính độ tương đồng Cosine với 879 vector pháp lý (`fused_embeddings`, `title_embeddings`, `passage_embeddings`).
   - **Reciprocal Rank Fusion (RRF, $k=60$)**:
     $$\text{Score}_{\text{RRF}}(d) = \frac{1}{60 + \text{Rank}_{\text{BM25}}(d)} + \frac{1}{60 + \text{Rank}_{\text{Dense}}(d)} + \text{Boost}_{\text{VisualPinning}}(d)$$

3. **Stage 3 — 1-Hop Multi-Relational Legal Knowledge Graph Traversal**:
   - Từ các nút hạt giống (Seed Nodes) đứng đầu RRF, thuật toán lan truyền 1 bước (1-Hop) trên đồ thị tri thức pháp lý (879 nút, 17,762 cạnh có hướng) theo các quan hệ `DEFINED_IN_QCVN41`, `GOVERNED_BY_TRAFFIC_LAW`, `PENALIZED_BY_DECREE`, `UPDATED_BY_ND168`, `COORDINATED_SIGN_MARKING`, `HIERARCHY_RULE`.
   - Đảm bảo **Top-8 Legal Chunks** trả về cho mỗi câu hỏi luôn bao gồm đầy đủ cả: **(1) Định nghĩa biển báo/vạch kẻ đường theo QCVN 41:2019** và **(2) Quy tắc giao thông / Chế tài xử phạt theo Luật GTĐB, Nghị định 100/2019 & Nghị định 168/2024**.

---

## 2. Cấu trúc thư mục đầu ra (`Dataset/Dataset_Inference/Phase_3`)

Mỗi video có một thư mục riêng mang tên `<video_id>`, bên trong gồm 2 thư mục con **`inputs/`** và **`outputs/`**:

```text
Dataset/Dataset_Inference/Phase_3/
└── <video_id>/
    ├── inputs/
    │   ├── <video_id>_phase1_scenes.json          # Kết quả Scene-level từ Phase 1 (Step 5)
    │   ├── <video_id>_phase1_tracks.json          # Kết quả nhận diện Track biển báo từ Phase 1 (Step 4)
    │   ├── <video_id>_phase2_grounding.json       # Kết quả Temporal Grounding & Top-K Keyframes từ Phase 2
    │   ├── <video_id>_questions.json              # Danh sách câu hỏi & các lựa chọn
    │   ├── active_crops/                          # Các ảnh crop biển báo chất lượng cao từ Phase 1/2
    │   └── grounded_keyframes/<question_id>/      # Các ảnh Top-4 Keyframes đã chọn từ Phase 2
    └── outputs/
        ├── <video_id>_phase3_rag_retrieval.json   # Kết quả RAG tổng thể (nội dung điều luật, điểm số, subgraph, vector preview)
        ├── vectors/
        │   ├── <video_id>_rag_vectors.pt          # PyTorch Tensor bundle (Query vector [768] + Top-K vectors [K, 768] + Cosine matrix)
        │   └── <question_id>_vectors.json         # Toàn bộ vector 768 chiều (float) của Query và Top-8 Legal Chunks
        ├── retrieved_contexts/
        │   └── <question_id>_legal_context.md     # Ngữ cảnh pháp lý tiếng Việt đóng gói sẵn để đưa vào VLM ở Phase 4
        └── visualizations/
            └── <question_id>_graph_rag_dashboard.png # Dashboard 4-panel: Điểm RRF/Graph, Đồ thị Subgraph, Fingerprint Vector 768-D & Ma trận Cosine
```

---

## 3. Câu lệnh chạy Inference

```powershell
python "src\Phase_3\Inference\run_phase3_inference.py" --videos 0ad45230_447_clip_006_0031_0037_N 00af5b3a_305_clip_003_0012_0018_N 00b9d4a3_129_clip_002_0009_0015_N
```
