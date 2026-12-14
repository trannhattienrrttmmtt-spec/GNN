# Độ ổn định Late Fusion RF AF + GAT AF

**Phạm vi:** 5 checkpoint GAT AF đã huấn luyện, seed 42/100/2024/777/999. Đây là phân tích exploratory/post-hoc vì Test đã được quan sát trong quá trình phát triển. RF được giữ cố định; không huấn luyện lại GNN.

## Kiểm tra artifact và giao thức

- Tái sử dụng RF AF seed 42 đã tái tạo/kiểm chứng; cùng một estimator và scaler được dùng cho cả 5 GAT seed. RF-only Test F1 0.7877 (CSV Tuần 3 0.7877).
- Năm checkpoint GAT AF có metadata hợp lệ, seed/model/feature mode/chiều/scaler và Validation threshold khớp CSV Temporal v2.
- Giữ nguyên node ordering, Illicit=1/Licit=0, split Train ≤30, Validation 31–34, Test ≥35; StandardScaler chỉ fit Train; inference Test theo temporal prefix từng time step.
- Với mỗi seed, alpha được chọn từ lưới 0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0 và threshold bằng Validation. Tie-break: F1 cao nhất, sau đó PR-AUC, rồi alpha thấp nhất.
- Sau khi khóa đủ 5 cấu hình trên Validation, Test được chấm cho RF cố định và đúng một fusion đã chọn trên mỗi seed. Alpha chưa chọn không được thử trên Test.

## Kết quả từng seed

| Seed | Alpha | Threshold | Val F1 | Val PR-AUC | Test Precision | Test Recall | Test F1 | Test PR-AUC | Δ F1 so với RF |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.30 | 0.44 | 0.9763 | 0.9911 | 0.9265 | 0.7221 | 0.8116 | 0.7901 | +0.0239 |
| 100 | 0.20 | 0.44 | 0.9763 | 0.9919 | 0.9072 | 0.7221 | 0.8041 | 0.7907 | +0.0164 |
| 777 | 0.30 | 0.42 | 0.9763 | 0.9910 | 0.8965 | 0.7276 | 0.8033 | 0.7901 | +0.0156 |
| 999 | 0.05 | 0.38 | 0.9744 | 0.9925 | 0.7872 | 0.7276 | 0.7562 | 0.7922 | -0.0315 |
| 2024 | 0.30 | 0.44 | 0.9773 | 0.9905 | 0.9248 | 0.7156 | 0.8069 | 0.7894 | +0.0192 |

## Mean ± std và paired differences

| Mô hình | Precision | Recall | F1 | PR-AUC | Δ F1 vs RF | Seed tốt hơn RF | Seed kém hơn RF |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF AF-only (cố định) | 0.8678 | 0.7211 | 0.7877 | 0.7909 | — | — | — |
| RF + GAT late fusion | 0.8884 ± 0.0580 | 0.7230 ± 0.0050 | 0.7964 ± 0.0227 | 0.7905 ± 0.0010 | +0.0087 ± 0.0227 | 4 / 5 | 1 / 5 |

RF baseline trên Test: Precision 0.8678, Recall 0.7211, F1 0.7877, PR-AUC 0.7909.

## Đánh giá độ ổn định

- Late Fusion F1 vượt RF ở 4/5 seed và thấp hơn ở 1/5 seed; mean paired ΔF1=+0.0087 ± 0.0227.
- Mean F1 fusion 0.7964 ± 0.0227; mean PR-AUC 0.7905 ± 0.0010. RF baseline là một model cố định, không có std qua seed.
- Paired difference nghĩa là so sánh từng GAT seed với cùng RF predictions trên cùng Test. Các năm delta không độc lập: Test giống nhau và RF không đổi giữa seed.
- Do Test đã được quan sát trong phát triển, đây không phải xác nhận độc lập; không chọn mô hình triển khai dựa trên bảng này.
- Xem `late_fusion_gat_validation_grid.csv` để kiểm tra đầy đủ 10 alpha cho từng seed; lựa chọn chỉ dựa trên Validation.
