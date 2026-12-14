# Late Fusion — RF AF + GraphSAGE/GAT AF, Seed 42

**Trạng thái:** exploratory/post-hoc. Test đã được quan sát trong các thí nghiệm trước. Alpha và threshold chỉ được chọn trên Validation; không chọn alpha bằng Test. Chỉ chạy seed 42.

## Artifact và khả năng tái tạo

- Không tìm thấy artifact estimator RF AF Tuần 3 đã lưu. Vì vậy RF được huấn luyện lại từ đầu theo `run_baselines.py`: 166 AF features, StandardScaler fit trên Train, 200 cây, max_depth=16, `balanced_subsample`, seed 42. Kết quả có thể lệch nhẹ do phiên bản thư viện/runtime.
- RF mới khớp Validation threshold với CSV Tuần 3: Δ=+0.0000; Validation F1 Δ=+0.0000. RF Test F1 mới 0.7877; giá trị CSV Tuần 3 0.7877.
- GraphSAGE và GAT AF seed 42 checkpoint hợp lệ; kiến trúc, scaler Train-only, feature mode, class mapping, threshold source và Validation metrics được kiểm tra. Inference dùng đúng node order và temporal prefixes.
- Unknown không tham gia supervised metrics; Illicit=1, Licit=0. Train ≤30, Validation 31–34, Test ≥35.

## Chọn alpha trên Validation

Alpha được quét trên lưới cố định: 0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0. Với mỗi alpha, threshold được chọn bằng Validation Illicit F1 theo grid dự án; alpha được chọn bằng F1 cao nhất, tie-break theo PR-AUC rồi alpha nhỏ hơn.
| GNN | Alpha | Threshold | Val Precision | Val Recall | Val F1 | Val PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| RF + GraphSAGE | 0.05 | 0.44 | 0.9820 | 0.9685 | 0.9752 | 0.9923 |
| RF + GAT | 0.30 | 0.44 | 0.9802 | 0.9724 | 0.9763 | 0.9911 |

## Metrics

| Variant | Alpha | Threshold | Val F1 | Val PR-AUC | Test Precision | Test Recall | Test F1 | Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RF-only | 0.00 | 0.44 | 0.9742 | 0.9923 | 0.8678 | 0.7211 | 0.7877 | 0.7909 |
| GraphSAGE-only | 1.00 | 0.44 | 0.8291 | 0.9099 | 0.4527 | 0.5660 | 0.5031 | 0.5217 |
| GAT-only | 1.00 | 0.54 | 0.8113 | 0.8854 | 0.6239 | 0.5069 | 0.5593 | 0.5962 |
| RF + GraphSAGE late fusion | 0.05 | 0.44 | 0.9752 | 0.9923 | 0.8804 | 0.7202 | 0.7923 | 0.7920 |
| RF + GAT late fusion | 0.30 | 0.44 | 0.9763 | 0.9911 | 0.9265 | 0.7221 | 0.8116 | 0.7901 |

## Tín hiệu bổ sung trên Validation

RF bỏ sót 17 giao dịch Illicit trên Validation ở threshold RF-only 0.44.
- GraphSAGE gọi đúng 3 trong số các giao dịch Illicit RF bỏ sót, khi dùng threshold standalone GNN 0.44; Pearson correlation RF/GNN probability = 0.8374.
- GAT gọi đúng 3 trong số các giao dịch Illicit RF bỏ sót, khi dùng threshold standalone GNN 0.54; Pearson correlation RF/GNN probability = 0.8093.

### Precision/Recall theo alpha — GraphSAGE

| Alpha | Threshold | Precision | Recall | F1 | PR-AUC |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.44 | 0.9820 | 0.9665 | 0.9742 | 0.9923 |
| 0.05 | 0.44 | 0.9820 | 0.9685 | 0.9752 | 0.9923 |
| 0.10 | 0.42 | 0.9801 | 0.9685 | 0.9743 | 0.9923 |
| 0.15 | 0.46 | 0.9820 | 0.9685 | 0.9752 | 0.9921 |
| 0.20 | 0.42 | 0.9782 | 0.9705 | 0.9743 | 0.9920 |
| 0.30 | 0.50 | 0.9839 | 0.9626 | 0.9731 | 0.9918 |
| 0.40 | 0.46 | 0.9800 | 0.9626 | 0.9712 | 0.9904 |
| 0.50 | 0.48 | 0.9758 | 0.9508 | 0.9631 | 0.9879 |
| 0.75 | 0.44 | 0.8564 | 0.9272 | 0.8904 | 0.9665 |
| 1.00 | 0.44 | 0.7967 | 0.8642 | 0.8291 | 0.9099 |

### Precision/Recall theo alpha — GAT

| Alpha | Threshold | Precision | Recall | F1 | PR-AUC |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.44 | 0.9820 | 0.9665 | 0.9742 | 0.9923 |
| 0.05 | 0.38 | 0.9725 | 0.9744 | 0.9735 | 0.9923 |
| 0.10 | 0.42 | 0.9801 | 0.9705 | 0.9753 | 0.9922 |
| 0.15 | 0.42 | 0.9801 | 0.9705 | 0.9753 | 0.9921 |
| 0.20 | 0.42 | 0.9782 | 0.9724 | 0.9753 | 0.9918 |
| 0.30 | 0.44 | 0.9802 | 0.9724 | 0.9763 | 0.9911 |
| 0.40 | 0.44 | 0.9782 | 0.9724 | 0.9753 | 0.9903 |
| 0.50 | 0.50 | 0.9857 | 0.9528 | 0.9690 | 0.9883 |
| 0.75 | 0.40 | 0.8875 | 0.9469 | 0.9162 | 0.9682 |
| 1.00 | 0.54 | 0.9034 | 0.7362 | 0.8113 | 0.8854 |

- RF + GraphSAGE: selected fusion Validation F1 change vs RF-only (alpha=0) = +0.0010; PR-AUC change = +0.0000. Fusion improves Validation under the fixed search.
- RF + GAT: selected fusion Validation F1 change vs RF-only (alpha=0) = +0.0021; PR-AUC change = -0.0011. Fusion improves Validation under the fixed search.

### So sánh Test post-hoc với RF AF-only

- RF + GraphSAGE: Test F1 Δ=+0.0046, PR-AUC Δ=+0.0011, Precision Δ=+0.0126, Recall Δ=-0.0009 so với RF-only. Đây là quan sát post-hoc, không phải bằng chứng xác nhận độc lập.
- RF + GAT: Test F1 Δ=+0.0239, PR-AUC Δ=-0.0008, Precision Δ=+0.0588, Recall Δ=+0.0009 so với RF-only. Đây là quan sát post-hoc, không phải bằng chứng xác nhận độc lập.

## Kết luận và giới hạn

- Validation alpha and threshold were jointly searched on the same Validation set, so the winning Validation score is subject to selection bias and is not an independent performance estimate.
- Test was scored only for RF-only, both standalone GNNs, and the alpha selected on Validation for each fusion. No unselected alpha was evaluated on Test.
- Because Test was previously observed, all Test comparisons are exploratory/post-hoc. Do not interpret them as independent confirmation or select a deployment winner from them.
- If selected alpha is 0, GNN contributed no Validation improvement under this search. If alpha>0 but metrics do not improve, do not claim useful extra signal.
- A more conclusive estimate requires a pre-registered independent temporal holdout or repeated future-time evaluation; no seeds beyond 42 were run here.
