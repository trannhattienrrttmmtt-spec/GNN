# Báo Cáo Đóng Băng Mô Hình Cuối Cùng (`final_model_freeze_report.md`)

- **Thời gian đóng băng (UTC)**: `2026-12-03T20:35:03.260115+00:00`
- **Mô hình chính thức (`Official Final Model`)**: **`12_TriFusion_RF_XGB_SAGE`** (`final-tri_fusion-5seeds-8c6b4a519c6a`) — `Val F1 = 0.9848 ± 0.0006` (#1/16), `Test F1 = 0.8149 ± 0.0092`.
- **Mô hình đối sánh gọn nhẹ (`Comparison Model`)**: **`08_Fusion_RF_GraphSAGE_Improved`** (`final-rf_bidir_sage-5seeds-161bc1e2349f`) — `Val F1 = 0.9807 ± 0.0006` (#6/16), `Test F1 = 0.8235 ± 0.0038`.
- **Bảo toàn gói XAI Tuần 5**: `week5-xai-af-seed42-26c2e41d0968` (`SHA256 = 0e029caff7478171...`, không thay đổi 1 byte).

## 1. Trọng Số Kết Hợp & Ngưỡng Phân Loại Đã Khóa Theo Từng Seed (Từ Validation `31–34`)

> **Lưu ý quan trọng**: Tuyệt đối không dùng cấu hình `alpha = 0.30, threshold = 0.44` cố định của gói `RF + GAT` Tuần 5 cũ. Mỗi seed sử dụng đúng trọng số và ngưỡng được tối ưu trên `Validation (31–34)` đã kiểm toán:

### A. `12_TriFusion_RF_XGB_SAGE` (`bundles/tri_fusion/`)
| Seed | `Bundle ID` | `(w_rf, w_xgb, w_sage)` | `Threshold (Val)` | `Val F1` | `Test F1` |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `42` | `final-tri_fusion-seed42-8611bc1339eb` | `(0.30, 0.50, 0.20)` | `0.42` | `0.9852` | `0.8006` |
| `100` | `final-tri_fusion-seed100-58e45b7a6775` | `(0.30, 0.40, 0.30)` | `0.48` | `0.9851` | `0.8209` |
| `777` | `final-tri_fusion-seed777-537bd9654e67` | `(0.45, 0.30, 0.25)` | `0.44` | `0.9841` | `0.8225` |
| `999` | `final-tri_fusion-seed999-9018edfdf6ec` | `(0.55, 0.30, 0.15)` | `0.44` | `0.9842` | `0.8107` |
| `2024` | `final-tri_fusion-seed2024-551150cdd45a` | `(0.50, 0.30, 0.20)` | `0.44` | `0.9852` | `0.8200` |

### B. `08_Fusion_RF_GraphSAGE_Improved` (`bundles/rf_bidir_sage/`)
| Seed | `Bundle ID` | `(w_rf, alpha_sage)` | `Threshold (Val)` | `Val F1` | `Test F1` |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `42` | `final-rf_bidir_sage-seed42-0bc9d1d8e584` | `(0.75, 0.25)` | `0.44` | `0.9811` | `0.8242` |
| `100` | `final-rf_bidir_sage-seed100-539215d198a4` | `(0.75, 0.25)` | `0.46` | `0.9800` | `0.8250` |
| `777` | `final-rf_bidir_sage-seed777-20f7293fbf4e` | `(0.80, 0.20)` | `0.40` | `0.9811` | `0.8246` |
| `999` | `final-rf_bidir_sage-seed999-4c41e2ea3787` | `(0.70, 0.30)` | `0.46` | `0.9811` | `0.8171` |
| `2024` | `final-rf_bidir_sage-seed2024-643db14702c7` | `(0.75, 0.25)` | `0.44` | `0.9801` | `0.8268` |

## 2. Xác Nhận Tương Đương Xác Suất & Sẵn Sàng Cho XAI / Web Demo
- Toàn bộ `55` tệp đóng băng trong `results/final_model/bundles/` đã được ghi mã băm tại `manifests/final_artifact_checksums.csv`.
- Xác suất `RF_Tuned` và `XGB_Tuned` nạp từ `.joblib` khớp `stage2_tabular_probs.npz` với sai số tuyệt đối tối đa `0.0`; xác suất `SAGE_Improved` (`use_residual=False`) nạp từ `.pt` khớp `stage3_gnn_probs.npz` với sai số dấu phẩy động 32-bit `<= 2.38e-07`.
- Cấu trúc bundle theo từng seed kèm `predictions_seed*.npz` (chứa tường minh `node_index`, `txId`, `time_step`, xác suất từng thành phần và xác suất kết hợp) đã sẵn sàng 100% để tích hợp SHAP + GNNExplainer và Web Demo ở giai đoạn tiếp theo.
