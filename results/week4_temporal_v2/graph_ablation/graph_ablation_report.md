# Graph Contribution Ablation — AF, Seed 42

**Trạng thái:** phân tích bổ sung mang tính khám phá. Test đã được quan sát ở các thí nghiệm trước; không dùng Test để chọn checkpoint, threshold, cấu hình hoặc trọng số Blend. Kết luận trên Test không phải xác nhận tổng quát hóa độc lập.

## Protocol và kiểm soát

- Cùng split thời gian: Train ≤30, Validation 31–34, Test ≥35; Unknown không tham gia loss/metric có nhãn.
- Dùng cùng seed 42, StandardScaler fit trên Train cho đầu vào GNN, class-weighted Focal Loss (γ=1.5), GraphSAGE 166→96→2, dropout 0.25, AdamW lr=0.002, weight decay=0.0001, 150 epochs; checkpoint C chọn bằng Validation F1 mỗi 10 epochs.
- RF/XGBoost cùng ngân sách 200 cây và tham số như Hybrid hiện tại; Blend cố định 0.65 RF + 0.35 XGBoost. Threshold từng cấu hình chọn bằng Validation theo cùng lưới 0.10–0.88 bước 0.02.
- A dùng 166 raw AF features. B tái sử dụng Hybrid AF seed 42. C huấn luyện lại GraphSAGE seed 42 với `edge_index` rỗng ở mỗi epoch và khi trích xuất embedding; không phải encoder graph đã huấn luyện rồi bỏ cạnh lúc inference.
- B và C đều có 262 cột (166 raw AF + 96 embedding × 0.25), giúp đối chiếu chiều đặc trưng. C là learned node-wise representation control; khác biệt B–C kiểm tra giá trị của message passing trong giao thức này.
- Train embeddings của B/C là in-sample embeddings từ encoder đã học trên Train labels, giống cách Hybrid hiện tại được huấn luyện. Không có nhãn Validation/Test đưa vào encoder hoặc embedding; Validation chỉ chọn checkpoint/threshold.
- B được tái tạo và đối chiếu threshold/Validation F1 với metadata Hybrid đã lưu trước khi mở Test; scaler, seed, model type, số chiều và hệ số embedding đã được xác minh.

## Kết quả seed 42

| Cấu hình | Chiều | Val Illicit F1 | Val PR-AUC | Test Precision | Test Recall | Test Illicit F1 | Test PR-AUC | GNN time (s) | Tree time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_AF_only | 166 | 0.9783 | 0.9931 | 0.8318 | 0.7304 | 0.7778 | 0.7927 | n/a (no GNN) | 3.7 |
| B_AF_plus_GraphSAGE | 262 | 0.8438 | 0.9243 | 0.4833 | 0.5485 | 0.5138 | 0.5464 | n/a (artifact reused) | n/a (artifact reused) |
| C_AF_plus_no_message_embeddings | 262 | 0.8338 | 0.9321 | 0.5714 | 0.5319 | 0.5509 | 0.5549 | 51.9 | 6.8 |

## Diễn giải

- B − A (thay đổi gồm cả thêm embedding và tăng số cột từ 166 lên 262): Test F1 thay đổi -0.2639. Đây là tổng tác động của biểu diễn + tăng chiều, chưa tách riêng tác động message passing.
- B − C (cùng 262 chiều, C được huấn luyện không cạnh): Test F1 thay đổi -0.0371. Đây là đối chiếu trực tiếp hơn về message passing, nhưng chỉ có một seed và Test đã được quan sát; không đủ để khẳng định lợi ích tổng quát.
- C − A kiểm tra learned node-wise embedding không dùng cạnh so với raw AF; chênh lệch này không phải đóng góp của graph.
- Training time B không có trong metadata của artifact cũ nên ghi n/a; A/C được đo trong lần chạy này. Các thời gian phụ thuộc CPU và môi trường.

## Artifact và khả năng tái lập

- Estimator artifact và metadata riêng được lưu trong `artifacts/`; C encoder checkpoint được lưu riêng.
- Tham số gốc, số cạnh Elliptic (234,355), feature mode AF, scaler Train-only và protocol temporal được giữ nguyên.
- Chạy lại bằng `python analyze_graph_ablation.py --device cpu`.
- Muốn xác nhận cải thiện tổng quát hóa cần protocol độc lập được định trước, chẳng hạn holdout thời gian mới chưa từng dùng để chọn mô hình, hoặc đánh giá lặp qua seeds trên protocol cố định.
