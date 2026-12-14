# Kiểm Định Quy Tắc Chọn Mô Hình & Nguy Cơ Test-Set Reuse (`model_selection_audit.md`)

Tài liệu này kiểm chứng độc lập quy trình lựa chọn mô hình trong `stage2_baselines.py`, `stage3_gnn.py` và `stage4_5_fusion_and_eval.py`, phân tách minh bạch giữa **mô hình được chọn chính thức bằng Validation**, **mô hình có điểm Test quan sát cao nhất**, và **các baseline tái lập được**.

---

## 1. Xếp Hạng Toàn Bộ 16 Cấu Hình Theo `Validation Illicit F1` (`time_step 31–34`)

Quy tắc chọn chính thức trong `stage4_5_fusion_and_eval.py` (dòng 525):
```python
val_winner_row = summary.sort_values(["Val_F1_Mean", "Val_PR_AUC_Mean"], ascending=False).iloc[0]
```

Bảng xếp hạng thực tế của toàn bộ 16 cấu hình (trung bình 5 seeds `42, 100, 777, 999, 2024`, sắp xếp giảm dần theo `Val_F1_Mean`):

| Hạng Val (Tổng 16) | Hạng Val (Chuẩn 13*) | Mã cấu hình (`Variant`) | `Val_F1_Mean ± Std` | `Val_PR_AUC` | `Test_F1_Mean ± Std` | `Test_PR_AUC` | Phân loại kiểm định |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **#1** | **#1** | **`12_TriFusion_RF_XGB_SAGE`** | **`0.9848 ± 0.0006`** | `0.9935` | **`0.8149 ± 0.0092`** | `0.7938` | **[A] Official Validation-Selected Model** |
| **#2** | **#2** | `11_TriFusion_RF_XGB_GAT` | `0.9838 ± 0.0009` | `0.9942` | `0.8075 ± 0.0160` | `0.7964` | Ứng viên Validation hạng 2 |
| **#3** | — | `15_TriFusion_RF_XGB_GAT_TrainPriorThresh` | `0.9829 ± 0.0024` | `0.9942` | `0.8132 ± 0.0157` | `0.7964` | Biến thể ngưỡng hiệu chỉnh prior |
| **#4** | **#3** | `07_Fusion_RF_GAT_Improved` | `0.9812 ± 0.0014` | `0.9937` | `0.8194 ± 0.0038` | `0.7952` | Fusion 2 mô hình có Val cao nhất |
| **#5** | **#4** | `10_Fusion_XGBoost_GAT_Improved` | `0.9809 ± 0.0011` | `0.9913` | `0.8007 ± 0.0036` | `0.7964` | Ứng viên Fusion cây + GNN |
| **#6** | **#5** | **`08_Fusion_RF_GraphSAGE_Improved`** | **`0.9807 ± 0.0006`** | `0.9922` | **`0.8235 ± 0.0038`** | `0.7919` | **[B] Highest Observed Test F1 (Post-hoc)** |
| **#7** | **#6** | `09_Fusion_RF_XGBoost_Tuned` | `0.9794 ± 0.0008` | `0.9934` | `0.7937 ± 0.0087` | `0.7928` | Fusion thuần Tabular (không GNN) |
| **#8** | **#7** | `13_Temporal_OOF_Stacking_4Models` | `0.9791 ± 0.0011` | `0.9929` | `0.7973 ± 0.0060` | **`0.8005`** | Highest Observed Test PR-AUC |
| **#9** | — | `16_Temporal_OOF_Stacking_TrainPriorThresh` | `0.9786 ± 0.0014` | `0.9929` | `0.8055 ± 0.0052` | `0.8005` | Biến thể ngưỡng hiệu chỉnh prior |
| **#10** | **#8** | `01_RF_W3_Baseline` | `0.9747 ± 0.0011` | `0.9910` | `0.7784 ± 0.0080` | `0.7870` | **[C] Reference Baseline (5 seeds)** |
| **#11** | **#9** | `03_RF_Tuned` | `0.9743 ± 0.0008` | `0.9915` | `0.7873 ± 0.0167` | `0.7882` | **[C] Strongest Standard-Thresh Standalone** |
| **#12** | — | `14_RF_Tuned_TrainPriorThresh` | `0.9735 ± 0.0013` | `0.9915` | `0.8084 ± 0.0153` | `0.7882` | Biến thể ngưỡng hiệu chỉnh prior |
| **#13** | **#10** | `04_XGB_Tuned` | `0.9733 ± 0.0015` | `0.9919` | `0.7730 ± 0.0069` | `0.7952` | Standalone XGBoost điều chuẩn |
| **#14** | **#11** | `02_XGB_W3_Baseline` | `0.9725 ± 0.0000` | `0.9937` | `0.7633 ± 0.0000` | `0.7953` | Reference XGBoost cũ |
| **#15** | **#12** | `05_GraphSAGE_Improved` | `0.9065 ± 0.0033` | `0.9470` | `0.5687 ± 0.0176` | `0.5048` | Standalone BiDir-GraphSAGE (có `.pt`) |
| **#16** | **#13** | `06_GAT_Improved` | `0.8821 ± 0.0259` | `0.9411` | `0.5957 ± 0.0281` | `0.5276` | **[C] Strongest Checkpoint-Saved GNN** |

*(\*Cột "Chuẩn 13" loại trừ 3 biến thể `14, 15, 16` vốn tối ưu hàm mục tiêu F1 có trọng số `prior_adjusted_val_f1` thay vì `Val_F1` thô. Lưu ý: Báo cáo gốc `performance_improvement_report.md` dòng 171 ghi nhầm `08_Fusion_RF_GraphSAGE_Improved` "đứng thứ 3 trên Validation"; thực tế theo bảng số liệu chính xác, mô hình này đứng **thứ 5** trong 13 cấu hình chuẩn và **thứ 6** trong toàn bộ 16 cấu hình — đứng thứ 3 chuẩn là `07_Fusion_RF_GAT_Improved`.)*

---

## 2. Phân Biệt Ba Vai Trò Khoa Học Bắt Buộc (A vs B vs C)

### A. Official Validation-Selected Model (`12_TriFusion_RF_XGB_SAGE`)
- **Kết quả xác minh**: `Validation F1 = 0.9848 ± 0.0006` | **`Test Illicit F1 = 0.8149 ± 0.0092`** (`Test Precision = 0.9290 ± 0.0278`, `Test Recall = 0.7261 ± 0.0042`, `Test PR-AUC = 0.7938 ± 0.0020`).
- **Tính hợp lệ**: Đây là **mô hình chính thức duy nhất** được phép báo cáo như kết quả của quy trình chọn mô hình tự động bằng Validation (`Val_F1_Mean` cao nhất tuyệt đối trong cả 16 cấu hình). Mã nguồn `stage4_5_fusion_and_eval.py` đã chọn đúng mô hình này mà không dùng bất kỳ thông tin nào từ Test.

### B. Highest Observed Test F1 (`08_Fusion_RF_GraphSAGE_Improved`)
- **Kết quả xác minh**: `Validation F1 = 0.9807 ± 0.0006` | **`Test Illicit F1 = 0.8235 ± 0.0038`** (`Test Precision = 0.9721 ± 0.0110`, `Test Recall = 0.7145 ± 0.0098`, `Test PR-AUC = 0.7919 ± 0.0023`).
- **Bản chất phương pháp luận**:
  - Đối với **bản thân từng seed** của `08_Fusion_RF_GraphSAGE_Improved`, trọng số `α` (`0.20–0.30`) và ngưỡng `p*` (`0.40–0.46`) **hoàn toàn được chọn trên Validation (`31–34`)**, không hề tune trên Test.
  - Tuy nhiên, việc **chọn gia đình mô hình `08` ra khỏi 16 gia đình mô hình** để nhấn mạnh con số `0.8235` là **lựa chọn hậu nghiệm sau khi quan sát bảng Test (`post-hoc / oracle family selection across 16 candidates`)**, bởi trên Validation mô hình `08` (`0.9807`) xếp sau `12_TriFusion` (`0.9848`), `11_TriFusion_GAT` (`0.9838`), `07_Fusion_RF_GAT` (`0.9812`) và `10_Fusion_XGB_GAT` (`0.9809`).
  - Ngay cả trong nhóm **"Pairwise 2-Model Fusion"**, mô hình đứng #1 trên Validation là `07_Fusion_RF_GAT_Improved` (`Val F1 = 0.9812`, `Test F1 = 0.8194 ± 0.0038`), không phải `08_Fusion_RF_GraphSAGE_Improved` (`Val F1 = 0.9807`).
  - Bằng chứng bổ sung trong code: Trong `stage4_5_fusion_and_eval.py` (dòng 533–549), danh sách `key_models_for_ts` dùng để xuất phân tích theo từng bước thời gian (`stage5_regime_drift_summary.csv`) thậm chí đã không đưa `08_Fusion_RF_GraphSAGE_Improved` vào trước khi chạy, mà chỉ đưa `07_Fusion_RF_GAT_Improved` và tự động nối thêm `val_winner_name` (`12_TriFusion_RF_XGB_SAGE`).

### C. Strongest Reproducible Baselines
1. **Baseline tham chiếu nội bộ công bằng nhất (5 seeds)**:
   - `01_RF_W3_Baseline`: `Test F1 = 0.7784 ± 0.0080` (Seed 42 đơn lẻ đạt `0.7877`).
   - `Late Fusion RF + GAT` tham chiếu cũ (`week4_temporal_v2`): `Test F1 = 0.7964 ± 0.0227`.
2. **Baseline đơn lẻ cải tiến tốt nhất (chọn chuẩn trên `t <= 34`)**:
   - `03_RF_Tuned` (`RF_NoTS_dNone_cw3`): `Test F1 = 0.7873 ± 0.0167` (tái lập chính xác `100%` bằng code + `random_state`, dù không lưu file `.joblib` riêng; xác suất đã lưu tại `stage2_tabular_probs.npz`).
3. **Mô hình GNN độc lập có đầy đủ binary checkpoint `.pt` trên đĩa**:
   - `06_GAT_Improved` (`Test F1 = 0.5957 ± 0.0281`) và `05_GraphSAGE_Improved` (`Test F1 = 0.5687 ± 0.0176`).

---

## 3. Kiểm Định Nguy Cơ Test-Set Reuse & Selection Bias

1. **Quy tắc chọn có được thiết lập trước khi xem Test trong vòng chạy Stage 2–4 không?**
   - **Có ở cấp độ siêu tham số từng giai đoạn**: `stage2_baselines.py` khóa `RF_NoTS_dNone_cw3` và `XGB_NoTS_spw2_d8_reg` bằng `Selection_Composite_Val` (`t <= 34`); `stage3_gnn.py` khóa `SAGE_NoTS_Clip_BiDir_NoRes_CE25` và `GAT_NoTS_Clip_BiDir_Res_Focal25_do35` bằng `Selection_Composite_Val` (`t <= 34`); `stage4_5_fusion_and_eval.py` khóa `12_TriFusion_RF_XGB_SAGE` bằng `Val_F1_Mean` (`31–34`).
   - **Lưu ý về 3 cấu hình `14–16` (`TrainPriorThresh`)**: Các cấu hình hiệu chỉnh ngưỡng theo tỷ lệ lớp `π_train / π_val` được bổ sung sau khi phân tích kết quả Stage 2 thấy ngưỡng Validation bị thấp do đột biến tỷ lệ Illicit `17.00%` ở `Val 31–34`. Dù công thức trọng số `w_licit = 1.6602` chỉ dùng số đếm nhãn của `Train (1–30)` và `Val (31–34)` (không chạm nhãn Test), việc mở rộng danh sách lên 16 cấu hình làm tăng **bậc tự do thử nghiệm (multiplicity)** trên cùng một tập Test.
2. **Nguy cơ Adaptive Test-Set Reuse xuyên suốt lịch sử dự án**:
   - Tập Test `time_step 35–49` của Elliptic là cố định và đã được đánh giá lặp lại qua nhiều tuần phát triển trước đó của repository (`Week 3`, `Week 4 v1`, `Week 4 temporal v2` loss/graph/hybrid ablations, `5-seed late fusion`).
   - Các hiện tượng đặc thù của tập Test — như sự sụp đổ Recall từ `step 43` và lợi ích của việc tăng mạnh Precision (giảm False Positives trên `15.587` nút Licit) — đã được biết trước về mặt định tính trong cộng đồng nghiên cứu Elliptic cũng như từ các báo cáo Tuần 3–4 của chính dự án. Do đó, điểm Test trong nghiên cứu này không còn mang tính "blind held-out vault" tuyệt đối như một tập dữ liệu tương lai chưa từng mở.
3. **Hiện tượng bão hòa tập Validation (`Validation Saturation Noise`)**:
   - Tập Validation `31–34` chỉ có `2.989` nút có nhãn (`508` Illicit). Ở vùng `Val F1 = 0.9807 – 0.9848`, khoảng cách `0.0041` giữa hạng #1 (`12_TriFusion`, tổng `FP + FN ≈ 15.4` nút) và hạng #6 (`08_Fusion_RF_SAGE`, tổng `FP + FN ≈ 19.4` nút) chỉ tương đương **~4 giao dịch trên 2.989 giao dịch (`0.13%`)**!
   - Vì khoảng cách `4` nút trên Validation nằm hoàn toàn trong biên độ nhiễu lấy mẫu hữu hạn, thứ hạng trên Validation không thể phân biệt hoàn hảo mô hình đạt `0.8149` với mô hình đạt `0.8235` trên `16.670` nút Test. **Quy tắc trung thực khoa học bắt buộc giữ nguyên `12_TriFusion_RF_XGB_SAGE` (`0.8149 ± 0.0092`) làm kết quả chính thức theo Validation, và chỉ báo cáo `08_Fusion_RF_GraphSAGE_Improved` (`0.8235 ± 0.0038`) như kết quả hậu nghiệm tốt nhất trong họ mô hình hai thành phần (post-hoc best 2-model fusion).**
