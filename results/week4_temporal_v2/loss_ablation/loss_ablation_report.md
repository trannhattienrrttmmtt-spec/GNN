# Loss Function Ablation — GraphSAGE AF, Seed 42

**Protocol:** exploratory add-on; the chronological Test split was already observed in prior work. No Test labels were used to choose checkpoints or thresholds. Only seed 42 was run.

## Metrics

| Loss | Val F1 | Val PR-AUC | Test Precision | Test Recall | Test F1 | Test PR-AUC | Best epoch | Training time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Class-weighted Focal Loss | 0.8291 | 0.9099 | 0.4527 | 0.5660 | 0.5031 | 0.5217 | not recorded | not recorded |
| Class-weighted Cross-Entropy | 0.8240 | 0.9035 | 0.5227 | 0.5633 | 0.5422 | 0.5735 | 150 | 16.1 |

## Kết luận cho seed 42

Weighted Cross-Entropy cải thiện F1 Test so với Focal Loss (Δ = +0.0391); Precision Δ=+0.0700, Recall Δ=-0.0028, PR-AUC Δ=+0.0518. Kết luận này chỉ mô tả lần chạy seed 42, không chứng minh ưu thế tổng quát.
Validation F1 Δ=-0.0051; Validation PR-AUC Δ=-0.0064. Cấu hình/checkpoint được chọn bằng Validation F1; threshold cũng chỉ được chọn trên Validation.

## Quy trình và giới hạn lịch sử

- Cùng seed 42, split thời gian, GraphSAGE AF (166 input, 96 hidden), dropout 0.25, AdamW lr=0.002, weight decay=0.0001, 150 epoch tối đa, validation mỗi 10 epoch, scaler fit trên Train và class weights Train-only.
- A dùng weighted Focal Loss (γ=1.5); B thay riêng loss bằng `CrossEntropyLoss(weight=class_weights)`. Không thay kiến trúc, dữ liệu hay ngưỡng chọn.
- Checkpoint Focal có metadata hợp lệ; threshold và Validation F1 tái tạo khớp CSV v2 (sai số không quá 1e-6). Chỉ số Test Focal được dùng lại từ CSV v2. Metadata không lưu best epoch, thời gian huấn luyện hoặc learning history; không thể khôi phục các đại lượng này từ state_dict.
- `loss_ablation_training_history.csv` ghi Train loss và Validation F1 thực tế mỗi epoch cho Cross-Entropy. Checkpoint chỉ được xét mỗi 10 epoch và epoch cuối, khớp cadence chọn checkpoint gốc. Không tạo lịch sử Focal giả.
- Biểu đồ hiển thị loss/F1 theo epoch của Cross-Entropy và đường ngang là Validation F1 duy nhất từ checkpoint Focal, không phải đường learning curve của Focal.
- CUDA scatter của PyTorch Geometric có thể không xác định tuyệt đối. Hai lần chạy cùng seed 42 trong quá trình ghi history dao động Test F1 từ 0.5393 (threshold 0.48) tới 0.5422 (threshold 0.52); báo cáo/checkpoint ở đây dùng lần cuối, tương ứng history đầy đủ từng epoch. Đây là dao động của cùng seed, không phải thêm seed.
- Đánh giá Test là post-hoc vì split này đã được quan sát. Cần seed lặp và/hoặc holdout thời gian độc lập được xác định trước để xác nhận kết luận.

## Artifact

- Checkpoint Focal tái sử dụng: `checkpoints/week4_temporal_v2/AF_sage_seed42.pt`.
- Checkpoint weighted Cross-Entropy và metadata nằm cùng thư mục kết quả.
- Thiết bị Cross-Entropy: cuda. Nguồn CSV đối chiếu Focal: `results\week4_temporal_v2\week4_gnn_v2_all_seeds.csv`.
