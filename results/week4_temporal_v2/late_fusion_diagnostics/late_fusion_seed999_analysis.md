# Chẩn đoán Late Fusion seed 999

**Phạm vi:** phân tích hậu nghiệm; không huấn luyện model, không đổi alpha/threshold, không tìm kiếm lại trên Test. Kết quả Test chỉ mô tả cấu hình đã khóa từ thí nghiệm trước.

## Kiểm tra tính nhất quán

- Cùng RF AF tái tạo, scaler Train-only, node order, class mapping và split thời gian. GAT checkpoint từng seed khớp metadata và Validation CSV Temporal v2.
- Alpha/threshold được đọc từ kết quả đã khóa và được tái tính bằng cùng lưới cố định. Test metrics tái tạo khớp CSV late-fusion 5 seeds.
- Seed 999 cấu hình cố định: α=0.05, threshold Fusion=0.38; RF threshold=0.44; GAT standalone threshold=0.52.

## Validation: seed 999 và các seed khác

| Seed | α | threshold | GAT F1 | GAT PR-AUC | Fusion F1 | Fusion PR-AUC | Pearson | Spearman |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.30 | 0.44 | 0.8113 | 0.8854 | 0.9763 | 0.9911 | 0.8093 | 0.5935 |
| 100 | 0.20 | 0.44 | 0.8087 | 0.8865 | 0.9763 | 0.9919 | 0.8141 | 0.5726 |
| 777 | 0.30 | 0.42 | 0.7945 | 0.8678 | 0.9763 | 0.9910 | 0.8019 | 0.5661 |
| 999 | 0.05 | 0.38 | 0.8157 | 0.8922 | 0.9744 | 0.9925 | 0.8184 | 0.5805 |
| 2024 | 0.30 | 0.44 | 0.7770 | 0.8636 | 0.9773 | 0.9905 | 0.7938 | 0.5855 |

Seed 999 GAT standalone Validation F1=0.8157, PR-AUC=0.8922; đây không phải seed yếu trên Validation. Fusion F1=0.9744 so với RF-only F1=0.9742, chênh lệch chỉ +0.0002; PR-AUC chênh lệch +0.0002. Alpha và threshold cùng được chọn trên Validation nên gain nhỏ này có nguy cơ selection bias.

## Seed 999: lưới alpha Validation

| α | threshold | Precision | Recall | F1 | PR-AUC |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.44 | 0.9820 | 0.9665 | 0.9742 | 0.9923 |
| 0.05 | 0.38 | 0.9744 | 0.9744 | 0.9744 | 0.9925 |
| 0.10 | 0.44 | 0.9801 | 0.9685 | 0.9743 | 0.9925 |
| 0.15 | 0.44 | 0.9801 | 0.9685 | 0.9743 | 0.9925 |
| 0.20 | 0.44 | 0.9801 | 0.9685 | 0.9743 | 0.9925 |
| 0.30 | 0.44 | 0.9762 | 0.9705 | 0.9733 | 0.9920 |
| 0.40 | 0.50 | 0.9918 | 0.9567 | 0.9739 | 0.9913 |
| 0.50 | 0.46 | 0.9722 | 0.9646 | 0.9684 | 0.9899 |
| 0.75 | 0.46 | 0.8790 | 0.9154 | 0.8968 | 0.9673 |
| 1.00 | 0.52 | 0.8351 | 0.7972 | 0.8157 | 0.8922 |

- α=0 (RF-only) Validation F1=0.9742. α=0.05 được chọn vì F1 cao nhất trong lưới theo quy tắc đã định; chênh lệch so với α=0 chỉ +0.0002, không lớn về thực tế. Threshold Fusion 0.38 thấp hơn RF threshold 0.44; lựa chọn này có thể làm quyết định dương tính nhạy hơn, nhưng không chứng minh nguyên nhân Test giảm.

## Xác suất và tương quan trên Validation

- Seed 999 Pearson corr(P_RF, P_GAT)=0.8184; Spearman=0.5805. Across five seeds, Pearson mean±std=0.8075±0.0098, Spearman=0.5796±0.0107. Tương quan cao nghĩa là hai bộ điểm thường cùng biến thiên; không loại trừ một số giao dịch bổ sung.

| P(Illicit) trên Validation, seed 999 | Nhãn Licit mean±std | Nhãn Illicit mean±std |
|---|---:|---:|
| RF | 0.0699 ± 0.0664 | 0.8465 ± 0.1807 |
| GAT | 0.1697 ± 0.1308 | 0.7090 ± 0.2151 |
| Fusion | 0.0749 ± 0.0655 | 0.8396 ± 0.1746 |
- Các mean/std xác suất theo nhãn Licit/Illicit được lưu theo từng seed trong `late_fusion_validation_diagnostics.csv`; biểu đồ phân phối tập trung vào seed 999 và chỉ dùng Validation.

## Overlap lỗi Validation

- RF bỏ sót 17 Illicit; GAT standalone nhận diện đúng 6 trong số đó; Fusion nhận diện đúng 4 ở alpha/threshold đã chọn.
- RF đúng nhưng GAT sai: 169; RF sai nhưng GAT đúng: 12. RF đúng nhưng Fusion sai: 4; RF sai nhưng Fusion sửa đúng: 4.

## Test seed 999: chỉ mô tả cấu hình đã khóa

| Model | α | threshold | TN | FP | FN | TP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF-only | 0.00 | 0.44 | 15468 | 119 | 302 | 781 | 0.8678 | 0.7211 | 0.7877 |
| GAT-only | 1.00 | 0.52 | 15244 | 343 | 516 | 567 | 0.6231 | 0.5235 | 0.5690 |
| RF + GAT fusion | 0.05 | 0.38 | 15374 | 213 | 295 | 788 | 0.7872 | 0.7276 | 0.7562 |

- RF Test F1=0.7877, Fusion Test F1=0.7562 (Δ=-0.0315); Precision thay đổi -0.0806, Recall +0.0065. Chênh lệch số lỗi: FP RF=119 → Fusion=213 (Δ=+94); FN RF=302 → Fusion=295 (Δ=-7).
- GAT standalone nhận diện đúng 15 trong 302 Illicit mà RF bỏ sót; Fusion giữ lại 7 trường hợp đó. Fusion tạo 94 false positive mới và sửa 0 RF false positive ở cấu hình đã khóa. Seed999 Fusion PR-AUC 0.7922 so với RF 0.7909; thứ hạng xác suất không suy giảm rõ, nhưng điểm quyết định tạo nhiều FP hơn. Không thể quy nguyên nhân chỉ cho threshold vì alpha và xác suất cũng khác.
- RF đúng nhưng Fusion sai: 94; RF sai nhưng Fusion sửa đúng: 7. GAT standalone threshold=0.52; fusion dùng alpha=0.05, threshold=0.38. Test không được dùng để thử threshold khác.

## Độ ổn định và kết luận

- Late Fusion Test F1 mean±std=0.7964±0.0227; Validation F1 mean±std=0.9761±0.0010. RF F1 cố định=0.7877; fusion cao hơn ở 4/5 seed, thấp hơn ở 1/5. Paired ΔF1 mean±std=+0.0087±0.0227.
- Seed 999 không có dấu hiệu yếu rõ trên Validation: GAT Validation F1 cao nhất trong nhóm seed; alpha fusion nhỏ và validation gain gần 0. Sự giảm Test gắn với kết quả vận hành cụ thể: precision giảm và số FP tăng so với RF, trong khi Recall tăng nhẹ và FN giảm nhẹ.
- Giả thuyết hợp lý nhưng chưa chứng minh: temporal distribution/calibration shift làm threshold đã chọn trên Validation kém phù hợp hơn ở Test; alpha nhỏ khiến Fusion vẫn gần RF, còn threshold 0.38 khác RF 0.44. Muốn phân biệt nguyên nhân cần dữ liệu tương lai độc lập hoặc phân tích calibration đã định trước.
- GAT có một lượng bổ sung trên Validation (nhận diện một số RF FN), nhưng tương quan xác suất cao và Validation F1 gain chỉ rất nhỏ. Lợi ích không ổn định đủ để chọn làm phương pháp chính đã xác nhận; nên trình bày Late Fusion là phương pháp kết hợp thử nghiệm.
- Không kiểm định thống kê coi năm seed là năm Test độc lập. Test đã được quan sát; toàn bộ Test diagnostics là post-hoc.
