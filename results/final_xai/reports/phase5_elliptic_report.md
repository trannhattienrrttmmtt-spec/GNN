# Báo Cáo Phase 5 (Nhánh A) — Giải Thích Mô Hình Học Có Giám Sát Trên Tập Elliptic (`phase5_elliptic_report.md`)

- **Thời điểm tạo (UTC)**: `2026-12-06T21:27:02.260352+00:00`
- **Official Bundle**: `final-tri_fusion-seed42-8611bc1339eb` (`w_RF=0.30, w_XGB=0.50, w_SAGE=0.20, threshold=0.42`)
- **Comparison Bundle**: `final-rf_bidir_sage-seed42-0bc9d1d8e584` (`w_RF=0.75, w_SAGE=0.25, threshold=0.44`)
- **Quy tắc chọn Seed 42**: Cố định trước theo thứ tự danh sách `[42, 100, 777, 999, 2024]`, hoàn toàn **không chọn theo Test F1** (Seed 42 có Historical Test F1 = `0.8006`, thấp nhất trong 5 seeds).
- **Bảo toàn dữ liệu & đặc trưng ẩn danh**: Không dùng bất kỳ dòng Test nào để làm background hay chọn mẫu giải thích; giữ nguyên tên ẩn danh `f_0 .. f_164` (không bịa ý nghĩa nghiệp vụ).

---

## 1. Phase 5A — Kiểm Chứng TreeSHAP (`RF_Tuned` & `XGB_Tuned`)

- **`RF_Tuned_seed42`**: `shap.TreeExplainer` (`tree_path_dependent`, đầu ra xác suất chính xác `P(Illicit=1)` tại cột lớp `1`):
  - Sai số cộng được tối đa (`max |expected_value + sum(SHAP) - P_RF|`) trên `512` nút Validation: **`1.44e-13` (`PASS`)**.
- **`XGB_Tuned_seed42`**:
  - Giải thích xác suất phục vụ Fusion: `shap.TreeExplainer(..., data=Train_256, feature_perturbation='interventional', model_output='probability')`:
    - Sai số cộng được tối đa trên `512` nút Validation: **`2.00e-07` (`PASS`)**.
  - Đối chứng `raw log-odds margin`: `TreeExplainer(xgb)` khớp `output_margin=True` với sai số tối đa **`1.00e-05`**, khẳng định không đánh đồng log-odds với đóng góp xác suất.

---

## 2. Phase 5B — Giải Thích Hai Hướng Cho `BiDir-GraphSAGE` (`DirectionalResGNN`)

- Wrapper khả vi `DifferentiableBiDirSAGE` tách biệt tường minh `edge_mask_fwd` (luồng UTXO gốc `u -> v` qua `conv1_fwd`, `conv2_fwd`) và `edge_mask_rev` (luồng truyền tin `v -> u` qua `conv1_rev`, `conv2_rev`), khớp **tuyệt đối `0.0` sai số float32** với `SAGEConv` gốc ở cả trạng thái đầy đủ lẫn xóa cạnh rời rạc.
- Sai số bảo toàn tích phân (`Completeness`) tối đa trên `32` nút Validation:
  - Feature IG: **`3.60e-02`**
  - Directional Edge IG: **`5.65e-05`**

---

## 3. Phase 5C — Phân Rã `Tri-Fusion` Đúng Đơn Vị

- Sai số công thức `0.30*P_RF + 0.50*P_XGB + 0.20*P_SAGE` trên toàn bộ `2.989` nút Validation: **`2.98e-08`**.
- Tách bạch rõ 3 tầng: (1) Phân rã xác suất thành phần & độ lệch so với ngưỡng `0.42`, (2) Đóng góp SHAP xác suất có trọng số của nhánh bảng `0.30*phi_RF + 0.50*phi_XGB` (chiếm `80%` trọng số Fusion), và (3) Độ nhạy đặc trưng/cấu trúc `0.20*IG_SAGE` (không gộp chung đơn vị với TreeSHAP).

---

## 4. Kết Quả Feature Fidelity & Edge Fidelity Trên Nhánh Elliptic

### 4.1 Feature Fidelity
| Mô hình | Phương pháp | Ngân sách | Top \|ΔP\| | Random \|ΔP\| (`Mean ± SD`) | Bottom \|ΔP\| | Tỷ số Top/Random | Win Rate | Đánh giá |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Elliptic_RF_Tuned` | `TreeSHAP_Probability` | `10%` (`17`) | `0.3455` | `0.1402 ± 0.0116` | `0.0173` | `2.46x` | `96.9%` | `PASS` |
| `Elliptic_RF_Tuned` | `TreeSHAP_Probability` | `20%` (`33`) | `0.3915` | `0.2201 ± 0.0094` | `0.0362` | `1.78x` | `87.5%` | `PASS` |
| `Elliptic_RF_Tuned` | `TreeSHAP_Probability` | `50%` (`83`) | `0.4452` | `0.3278 ± 0.0054` | `0.1520` | `1.36x` | `93.8%` | `PASS` |
| `Elliptic_XGB_Tuned` | `TreeSHAP_Interventional_Prob` | `10%` (`17`) | `0.5109` | `0.0956 ± 0.0269` | `0.0023` | `5.34x` | `96.9%` | `PASS` |
| `Elliptic_XGB_Tuned` | `TreeSHAP_Interventional_Prob` | `20%` (`33`) | `0.5099` | `0.2215 ± 0.0356` | `0.0097` | `2.30x` | `96.9%` | `PASS` |
| `Elliptic_XGB_Tuned` | `TreeSHAP_Interventional_Prob` | `50%` (`83`) | `0.5099` | `0.4887 ± 0.0091` | `0.0400` | `1.04x` | `90.6%` | `PASS` |
| `Elliptic_BiDir_GraphSAGE` | `Integrated_Gradients_Feature` | `10%` (`17`) | `0.3158` | `0.0639 ± 0.0206` | `0.0057` | `4.94x` | `68.8%` | `PASS` |
| `Elliptic_BiDir_GraphSAGE` | `Integrated_Gradients_Feature` | `20%` (`33`) | `0.3285` | `0.1086 ± 0.0383` | `0.0070` | `3.03x` | `71.9%` | `PASS` |
| `Elliptic_BiDir_GraphSAGE` | `Integrated_Gradients_Feature` | `50%` (`83`) | `0.3710` | `0.2473 ± 0.0398` | `0.0313` | `1.50x` | `59.4%` | `LIMITED` |
| `Elliptic_BiDir_GraphSAGE` | `BiDir_GNNExplainer_FeatureMask` | `10%` (`17`) | `0.3748` | `0.0639 ± 0.0206` | `0.0127` | `5.87x` | `81.2%` | `PASS` |
| `Elliptic_BiDir_GraphSAGE` | `BiDir_GNNExplainer_FeatureMask` | `20%` (`33`) | `0.4155` | `0.1086 ± 0.0383` | `0.0310` | `3.83x` | `78.1%` | `PASS` |
| `Elliptic_BiDir_GraphSAGE` | `BiDir_GNNExplainer_FeatureMask` | `50%` (`83`) | `0.4216` | `0.2473 ± 0.0398` | `0.1200` | `1.70x` | `71.9%` | `PASS` |
| `Elliptic_Tri_Fusion` | `Weighted_Tabular_TreeSHAP` | `10%` (`17`) | `0.4088` | `0.0962 ± 0.0170` | `0.0088` | `4.25x` | `90.6%` | `PASS` |
| `Elliptic_Tri_Fusion` | `Weighted_Tabular_TreeSHAP` | `20%` (`33`) | `0.4361` | `0.1882 ± 0.0242` | `0.0202` | `2.32x` | `100.0%` | `PASS` |
| `Elliptic_Tri_Fusion` | `Weighted_Tabular_TreeSHAP` | `50%` (`83`) | `0.4705` | `0.3839 ± 0.0107` | `0.0793` | `1.23x` | `93.8%` | `PASS` |

### 4.2 Edge Fidelity
| Phương pháp | Ngân sách cạnh | Số nút có cạnh | Top \|ΔP\| | Random \|ΔP\| (`Mean ± SD`) | Bottom \|ΔP\| | Tỷ số Top/Random | Win Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Directional_Edge_IG` | `20%` | `32` | `0.2133` | `0.0826 ± 0.0448` | `0.0075` | `2.58x` | `93.8%` |
| `Directional_Edge_IG` | `50%` | `32` | `0.2086` | `0.1404 ± 0.0281` | `0.0158` | `1.49x` | `78.1%` |
| `BiDir_GNNExplainer_EdgeMask` | `20%` | `32` | `0.0351` | `0.0826 ± 0.0448` | `0.0544` | `0.43x` | `28.1%` |
| `BiDir_GNNExplainer_EdgeMask` | `50%` | `32` | `0.0659` | `0.1404 ± 0.0281` | `0.1947` | `0.47x` | `46.9%` |
