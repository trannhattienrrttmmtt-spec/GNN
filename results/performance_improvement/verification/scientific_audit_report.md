# Báo Cáo Kiểm Toán Khoa Học Độc Lập — Bản Hoàn Thiện Sau Khi Bổ Sung Đầy Đủ Checkpoints & Verified Bundles (`scientific_audit_report.md`)

- **Dự án kiểm định**: `C:\Users\Admin\Elliptic-GNN`
- **Thư mục bằng chứng kiểm định**: `results/performance_improvement/verification/`
- **Thư mục gói mô hình đã xác minh**: `results/performance_improvement/verified_bundles/`
- **Thời điểm cập nhật hoàn thiện**: `2026-12-03`

---

## Phân Tách Rõ Ba Trục Trạng Thái Kiểm Định (Mandatory 3-Axis Audit Status)

Để đảm bảo tính minh bạch học thuật cao nhất — **tuyệt đối không đánh đồng việc lưu trữ đủ file nhị phân với việc triệt tiêu thiên lệch chọn mô hình trên tập Test lịch sử** — báo cáo tách biệt rõ ba chiều đánh giá:

| Trục kiểm định | Trạng thái | Nội dung xác nhận cụ thể |
| :--- | :---: | :--- |
| **1. Artifact Reproducibility Status** *(Tính tái lập từ tệp lưu trữ)* | **`VERIFIED` (`100%` Đầy đủ)** | Đã lưu trữ độc lập trên đĩa toàn bộ 5 seeds (`42, 100, 777, 999, 2024`) gồm: `StandardScaler` (`.joblib`), `RF_Tuned` (`.joblib`), `XGB_Tuned` (`.joblib`), `BiDir-GraphSAGE` (`.pt`), `BiDir-GAT` (`.pt`), và đóng gói thành **2 Verified Model Bundles** độc lập kèm mã băm SHA256. Khi nạp lại từ đĩa, xác suất khớp tuyệt đối `0.0` (`RF`, `XGB`, `StandardScaler`) và `1.19e-07 – 2.38e-07` (`float32` `SAGE`/`GAT`) so với `.npz` gốc mà không cần huấn luyện lại. |
| **2. Numerical & Anti-Leakage Verification Status** *(Tính đúng đắn số học & chống rò rỉ kỹ thuật)* | **`VERIFIED` (`17/17 PASS`)** | Cả 5/5 seeds tái tạo chính xác `100%` mọi ma trận nhầm lẫn (`TP, FP, TN, FN`), `Precision`, `Recall`, `Illicit F1` (`ddof=1` & `ddof=0`), `PR-AUC`, `ROC-AUC`. Xác nhận `0` cạnh xuyên bước thời gian (`cross_timestep_edges = 0`), chặn tuyệt đối nút/cạnh tương lai `> t`, loại đúng cột 0 (`time_step`) giữ `165` cột `f_0..f_164`, `StandardScaler` chỉ fit trên `Train (1–30)`, hàm nén `5·arcsinh(z/5)` phi tham số, và chọn `alpha`/simplex/`threshold` hoàn toàn trên `Validation (31–34)`. |
| **3. Scientific Evaluation Limitations** *(Giới hạn phương pháp luận khoa học còn tồn tại)* | **CÒN TỒN TẠI *(Không thể xóa bỏ chỉ bằng việc lưu checkpoints)*** | **(a) Post-hoc Family Selection / Multiplicity**: Trong 16 biến thể đánh giá trên Test ở Stage 4–5, mô hình chính thức đứng **#1/16 trên Validation F1** là **`12_TriFusion_RF_XGB_SAGE`** (`Val F1 = 0.9848 ± 0.0006` -> **`Test F1 = 0.8149 ± 0.0092`**), còn **`08_Fusion_RF_GraphSAGE_Improved`** (`Val F1 = 0.9807 ± 0.0006` -> **`Test F1 = 0.8235 ± 0.0038`**) đứng **#6/16 tổng thể (#5/13 cấu hình ngưỡng chuẩn)** trên Validation và là mô hình có **Test F1 quan sát cao nhất (post-hoc Test-best)**.<br>**(b) Historical Test-Set Reuse**: Tập Test `35–49` đã được quan sát qua các vòng Tuần 3–6 trước đó.<br>**(c) Intra-Snapshot Transductive Assumption**: Trong cùng một bước `t` (2 tuần), cạnh ngược truyền tin từ giao dịch con cùng snapshot (`76.98%` nút Test), phù hợp phân tích lô hậu kiểm AML, không áp dụng cho mempool tức thời.<br>**(d) Khác biệt giao thức với Weber et al. (2019)**: Huấn luyện trên `1–30` + Val `31–34` thay vì huấn luyện trực tiếp trên `1–34`. |

---

## 1. Danh Mục Artifact Đã Hoàn Thiện & Hai Gói Verified Model Bundles

Toàn bộ danh mục tệp kèm `SHA256`, dung lượng byte, thời gian UTC và cấu hình mô hình được lưu tại [artifact_manifest.csv](file:///C:/Users/Admin/Elliptic-GNN/results/performance_improvement/verification/artifact_manifest.csv).

### 1.1. Các Binary Artifacts Độc Lập Trên Đĩa (`5/5 Seeds: 42, 100, 777, 999, 2024`)
1. **Bộ chuẩn hóa & Mô hình cây (`results/performance_improvement/tabular_artifacts/`)**:
   - `StandardScaler_NoTS_train30.joblib` & `StandardScaler_NoTS_seed{42,100,777,999,2024}.joblib` — Fit nghiêm ngặt trên `26.905` nút có nhãn của `Train (1–30)` trên đúng `165` đặc trưng `f_0..f_164` (đã loại bỏ `time_step` cột 0).
   - `RF_Tuned_seed{42,100,777,999,2024}.joblib` — `RF_NoTS_dNone_cw3` (`n_estimators=400, max_depth=None, max_features='sqrt', min_samples_leaf=1, class_weight={0: 1.0, 1: 3.0}`, 5 mã băm SHA256 phân biệt).
   - `XGB_Tuned_seed{42,100,777,999,2024}.joblib` — `XGB_NoTS_spw2_d8_reg` (`n_estimators=450, max_depth=8, lr=0.04, scale_pos_weight=2.0, subsample=0.85, colsample_bytree=0.60, min_child_weight=4, reg_alpha=0.5, reg_lambda=3.5`, 5 mã băm SHA256 phân biệt).
2. **Mô hình GNN hai chiều (`results/performance_improvement/gnn_artifacts/`)**:
   - `SAGE_Improved_seed{42,100,777,999,2024}.pt` — `SAGE_NoTS_Clip_BiDir_NoRes_CE25` (`arch='sage', hidden=128, bidirectional=True, use_residual=False, dropout=0.35, loss=ce(w=2.5)`).
   - `GAT_Improved_seed{42,100,777,999,2024}.pt` — `GAT_NoTS_Clip_BiDir_Res_Focal25_do35` (`arch='gat', hidden=128, heads=4, bidirectional=True, use_residual=True, dropout=0.35, loss=focal(w=2.5, gamma=1.5)`).

### 1.2. Đối Chiếu Nạp Lại Từ Đĩa So Với Mảng Xác Suất Gốc (`.npz`)
Kiểm tra tự động trong `finalize_and_verify_bundles.py` và `test_10_saved_tabular_joblib_reload_equivalence`:
- `RF_Tuned` nạp từ `.joblib` vs `stage2_tabular_probs.npz`: **`max_val_diff = 0.0`**, **`max_test_diff = 0.0`**.
- `XGB_Tuned` nạp từ `.joblib` vs `stage2_tabular_probs.npz`: **`max_val_diff = 0.0`**, **`max_test_diff = 0.0`**.
- `StandardScaler` (`mean_` & `scale_`) nạp từ `.joblib`: **`max_diff = 0.0`**.
- `SAGE_Improved` nạp từ `.pt` vs `stage3_gnn_probs.npz`: **`max_val_diff = 1.19e-07`**, **`max_test_diff = 2.38e-07`** (độ chính xác đơn IEEE-754 `float32`).

### 1.3. Hai Gói Verified Model Bundles Độc Lập (`results/performance_improvement/verified_bundles/`)
1. **Gói 1 — Mô hình chính thức chọn bởi Validation (`12_TriFusion_RF_XGB_SAGE`)**:
   - Đường dẫn: [verified_bundles/trifusion_rf_xgb_bidir_graphsage/](file:///C:/Users/Admin/Elliptic-GNN/results/performance_improvement/verified_bundles/trifusion_rf_xgb_bidir_graphsage/bundle_manifest.json)
   - `bundle_id`: `trifusion_rf_xgb_bidir_graphsage-e3f133306a4ee41f` (`24` tệp được kiểm tra mã băm SHA256 trong `artifact_checksums.csv`, kèm ánh xạ tường minh `val_node_indices`, `val_tx_ids`, `test_node_indices`, `test_tx_ids` trong `node_predictions_5seeds.npz`).
2. **Gói 2 — Mô hình có Test F1 quan sát cao nhất (`08_Fusion_RF_GraphSAGE_Improved`)**:
   - Đường dẫn: [verified_bundles/rf_bidir_graphsage/](file:///C:/Users/Admin/Elliptic-GNN/results/performance_improvement/verified_bundles/rf_bidir_graphsage/bundle_manifest.json)
   - `bundle_id`: `rf_bidir_graphsage-5ed70f6a8e7b4925` (`19` tệp được kiểm tra mã băm SHA256 trong `artifact_checksums.csv` kèm `node_predictions_5seeds.npz`).
3. **Bảo toàn nguyên vẹn 100% XAI Tuần 5–6 (`XAI_PRESERVE_01 = PASS`)**:
   - `results/week5_xai/verified_models/`: Toàn bộ `9/9` tệp giữ nguyên mã băm SHA256 không đổi 1 byte.
   - `results/week6_full_dataset_xai/`: Toàn bộ `915/915` tệp SHAP và GNNExplainer giữ nguyên vẹn, không bị ghi đè hay xóa bỏ.

---

## 2. Xác Minh Chống Rò Rỉ, Đồ Thị Hai Chiều, Đặc Trưng & Quy Tắc Kết Hợp (`17/17 PASS`)

Toàn bộ 17 bài kiểm tra rò rỉ và toàn vẹn dữ liệu tại [leakage_checks.csv](file:///C:/Users/Admin/Elliptic-GNN/results/performance_improvement/verification/leakage_checks.csv) đều đạt **`PASS`**:
1. **Data Split & Class Mapping**:
   - Ánh xạ nhãn chuẩn: `'1' -> 1 (Illicit, pos_label=1)`, `'2' -> 0 (Licit)`, `'unknown' -> -1`.
   - `Train (1–30)`: `26.905` nút có nhãn; `Validation (31–34)`: `2.989` nút có nhãn; `Test (35–49)`: `16.670` nút có nhãn. Ba mặt nạ rời nhau đôi một và loại bỏ tuyệt đối `157.205` nút `unknown` khỏi hàm loss cũng như chỉ số đánh giá.
2. **Feature Ordering, `NoTS` & Outlier Transformation**:
   - `AF` gốc có `166` cột (`time_step` tại cột 0 + `f_0..f_164`). Chế độ `NoTS` cắt `x_raw[:, 1:]` giữ chính xác `165` đặc trưng `f_0..f_164` theo đúng thứ tự cột gốc.
   - `StandardScaler` chỉ fit trên `26.905` nút Train có nhãn (`t <= 30`); phép nén ngoại lai $z_{\text{GNN}} = 5.0 \cdot \operatorname{arcsinh}(z / 5.0)$ dùng hằng số giải tích cố định `5.0`, bất biến tuyệt đối trước mọi nhiễu giả lập trên tập Test.
3. **Đồ thị 2 chiều `BiDir-GraphSAGE` (`use_residual=False`) & Bất biến thời gian**:
   - `cross_timestep_edges = 0`, `self_loops = 0`, `dup_directed = 0` trên toàn bộ `234.355` cạnh.
   - Cạnh ngược `edge_index.flip(0)` đi qua ma trận trọng số tích chập riêng `conv_rev` tách biệt khỏi `conv_fwd` (2 tầng `SAGEConv`, trường tiếp nhận 2-hop), đóng vai trò truyền tin biểu diễn GNN chứ không phải giao dịch Bitcoin ngược chiều.
   - Cấu hình `SAGE_Improved` được chọn trên Validation là **`SAGE_NoTS_Clip_BiDir_NoRes_CE25` (`use_residual = False`)**, dựa vào kết nối gốc nội tại `root_weight=True` của `SAGEConv` và `LayerNorm` trên từng nút.
   - Thử nghiệm phá hủy toàn bộ đặc trưng `> t` và bơm cạnh giả `t <-> t+5` cho thấy `build_prefix_view(cutoff=t)` sinh ra tensor `x` và `edge_index` giống hệt từng bit (`cpu_logit_diff = 0.00e+00`).

---

## 3. Kết Quả Tái Lập Thuần Từ Disk Checkpoints Qua 5 Seeds (`PureDiskCheckpoints`)

Xem bảng chi tiết tại [per_seed_verified_metrics.csv](file:///C:/Users/Admin/Elliptic-GNN/results/performance_improvement/verification/per_seed_verified_metrics.csv):

### 3.1. Mô Hình Chính Thức Chọn Bởi Validation (#1/16): `12_TriFusion_RF_XGB_SAGE`
| Seed | Trọng số Validation `(w_rf, w_xgb, w_sage)` | `Val p*` | `Val F1` | `Test Prec` | `Test Rec` | `Test F1` (Từ Disk Checkpoints) | `Test PR-AUC` | `Test TP / FP / TN / FN` | Sai lệch vs Báo cáo |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`42`** | `(0.30, 0.50, 0.20)` | `0.42` | `0.9852` | `0.8858` | `0.7304` | **`0.800607`** | `0.7967` | `791 / 102 / 15485 / 292` | `0.00e+00` |
| **`100`** | `(0.30, 0.40, 0.30)` | `0.48` | `0.9851` | `0.9558` | `0.7193` | **`0.820864`** | `0.7949` | `779 / 36 / 15551 / 304` | `0.00e+00` |
| **`777`** | `(0.45, 0.30, 0.25)` | `0.44` | `0.9841` | `0.9460` | `0.7276` | **`0.822547`** | `0.7934` | `788 / 45 / 15542 / 295` | `0.00e+00` |
| **`999`** | `(0.55, 0.30, 0.15)` | `0.44` | `0.9842` | `0.9182` | `0.7258` | **`0.810727`** | `0.7921` | `786 / 70 / 15517 / 297` | `0.00e+00` |
| **`2024`** | `(0.50, 0.30, 0.20)` | `0.44` | `0.9852` | `0.9392` | `0.7276` | **`0.819979`** | `0.7919` | `788 / 51 / 15536 / 295` | `0.00e+00` |
| **Mean ± Std (`ddof=1`)** | — | `0.444` | **`0.9848 ± 0.0006`** | `0.9290 ± 0.0278` | `0.7261 ± 0.0042` | **`0.814945 ± 0.009240`** | `0.7938 ± 0.0020` | `786.4 / 60.8 / 15526.2 / 296.6` | **`EXACT`** |

### 3.2. Mô Hình Có Test F1 Quan Sát Cao Nhất (#6/16 Val tổng thể, #5/13 chuẩn): `08_Fusion_RF_GraphSAGE_Improved`
| Seed | Trọng số Validation `α` | `Val p*` | `Val F1` | `Test Prec` | `Test Rec` | `Test F1` (Từ Disk Checkpoints) | `Test PR-AUC` | `Test TP / FP / TN / FN` | Sai lệch vs Báo cáo |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`42`** | `0.25` | `0.44` | `0.9811` | `0.9665` | `0.7184` | **`0.824153`** | `0.7948` | `778 / 27 / 15560 / 305` | `0.00e+00` |
| **`100`** | `0.25` | `0.46` | `0.9800` | `0.9809` | `0.7119` | **`0.825040`** | `0.7933` | `771 / 15 / 15572 / 312` | `0.00e+00` |
| **`777`** | `0.20` | `0.40` | `0.9811` | `0.9562` | `0.7248` | **`0.824580`** | `0.7921` | `785 / 36 / 15551 / 298` | `0.00e+00` |
| **`999`** | `0.30` | `0.46` | `0.9811` | `0.9831` | `0.6990` | **`0.817053`** | `0.7892` | `757 / 13 / 15574 / 326` | `0.00e+00` |
| **`2024`** | `0.25` | `0.44` | `0.9801` | `0.9737` | `0.7184` | **`0.826780`** | `0.7902` | `778 / 21 / 15566 / 305` | `0.00e+00` |
| **Mean ± Std (`ddof=1`)** | `0.25 ± 0.035` | `0.440` | **`0.9807 ± 0.0006`** | **`0.9721 ± 0.0110`** | `0.7145 ± 0.0098` | **`0.823521 ± 0.003751`** | `0.7919 ± 0.0023` | `773.8 / 22.4 / 15564.6 / 309.2` | **`EXACT`** |

---

## 4. Thống Kê Regime Drift Qua Đủ 5 Seeds (`Steps 35–42` vs `Steps 43–49`)

Chi tiết từng seed và bảng tổng hợp lưu tại [regime_drift_5seeds_per_seed.csv](file:///C:/Users/Admin/Elliptic-GNN/results/performance_improvement/verification/regime_drift_5seeds_per_seed.csv) và [regime_drift_5seeds_summary.csv](file:///C:/Users/Admin/Elliptic-GNN/results/performance_improvement/verification/regime_drift_5seeds_summary.csv):

| Mô hình (`5 seeds`, `ddof=1`) | `Pre-Drift (Steps 35–42)`: `Prec` | `Pre-Drift`: `Rec` | `Pre-Drift`: `Illicit F1` | `Post-Drift (Steps 43–49)`: `Prec` | `Post-Drift`: `Rec` | `Post-Drift`: `Illicit F1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_RF_W3_Baseline` | `0.9201 ± 0.0089` | `0.8558 ± 0.0021` | `0.8868 ± 0.0039` | `0.0299 ± 0.0086` | `0.0142 ± 0.0032` | `0.0191 ± 0.0046` |
| `03_RF_Tuned` | `0.9291 ± 0.0270` | `0.8584 ± 0.0065` | `0.8921 ± 0.0090` | `0.0473 ± 0.0236` | `0.0178 ± 0.0000` | `0.0250 ± 0.0029` |
| `04_XGB_Tuned` | `0.8997 ± 0.0090` | `0.8586 ± 0.0014` | `0.8787 ± 0.0044` | `0.0390 ± 0.0091` | `0.0189 ± 0.0026` | `0.0254 ± 0.0043` |
| `05_GraphSAGE_Improved` | `0.6716 ± 0.0355` | `0.6182 ± 0.0096` | `0.6433 ± 0.0161` | `0.0483 ± 0.0221` | `0.0189 ± 0.0026` | `0.0268 ± 0.0059` |
| `06_GAT_Improved` | `0.7322 ± 0.0818` | `0.6147 ± 0.0198` | `0.6660 ± 0.0301` | `0.0485 ± 0.0430` | `0.0095 ± 0.0053` | `0.0153 ± 0.0087` |
| `07_Fusion_RF_GAT_Improved` | `0.9630 ± 0.0119` | `0.8540 ± 0.0086` | `0.9052 ± 0.0009` | `0.1771 ± 0.0753` | `0.0154 ± 0.0032` | `0.0277 ± 0.0048` |
| **`08_Fusion_RF_GraphSAGE_Improved`** | **`0.9825 ± 0.0052`** | `0.8435 ± 0.0116` | **`0.9077 ± 0.0047`** | **`0.2812 ± 0.0948`** | `0.0166 ± 0.0026` | **`0.0310 ± 0.0046`** |
| **`12_TriFusion_RF_XGB_SAGE` ★** | `0.9588 ± 0.0134` | `0.8571 ± 0.0049` | **`0.9051 ± 0.0045`** | `0.1178 ± 0.0481` | `0.0178 ± 0.0000` | `0.0303 ± 0.0021` |

---

## 5. Tổng Kết Các Đính Chính Đã Thực Hiện & Khuyến Nghị Trình Bày Học Thuật

1. **Đã hoàn thiện 100% lưu trữ binary artifacts & verified bundles**: Không còn khoảng trống thiếu checkpoint `.joblib` của `RF_Tuned`, `XGB_Tuned` hay `StandardScaler`.
2. **Đã đính chính chính xác báo cáo nghiên cứu ([performance_improvement_report.md](file:///C:/Users/Admin/Elliptic-GNN/results/performance_improvement/performance_improvement_report.md))**:
   - Ghi rõ `SAGE_Improved` sử dụng `use_residual=False` (`SAGE_NoTS_Clip_BiDir_NoRes_CE25`).
   - Ghi rõ `08_Fusion_RF_GraphSAGE_Improved` xếp **thứ 6/16 tổng thể** (**thứ 5/13** nhóm ngưỡng chuẩn) trên Validation.
   - Phân định rõ `12_TriFusion_RF_XGB_SAGE` (`0.8149 ± 0.0092`) là **mô hình chính thức được chọn bằng Validation F1** và `08_Fusion_RF_GraphSAGE_Improved` (`0.8235 ± 0.0038`) là **mô hình có Test F1 quan sát cao nhất**.
   - Bổ sung bảng thống kê regime drift (`35–42` vs `43–49`) cho đủ **5 seeds**.
3. **Giữ nguyên tính trung thực về giới hạn khoa học**: Việc hoàn thiện checkpoints giúp nâng **Artifact Reproducibility** và **Numerical Verification** lên mức **`VERIFIED`**, nhưng các giới hạn phương pháp luận (**test-set reuse qua lịch sử dự án**, **post-hoc family multiplicity trên 16 biến thể**, **snapshot-transductive trong cùng bước thời gian `t`**, và **khác biệt số bước huấn luyện `1–30` so với `1–34` của Weber et al., 2019**) vẫn được giữ nguyên và công bố minh bạch. Web Demo và toàn bộ kết quả SHAP/GNNExplainer Tuần 5–6 được giữ nguyên trạng 100%.
