# Báo Cáo Nghiên Cứu Cải Thiện Hiệu Năng Mô Hình Phát Hiện Giao Dịch Bất Hợp Pháp (Elliptic Bitcoin)

- **Dự án**: `Elliptic-GNN` (`C:\Users\Admin\Elliptic-GNN`)
- **Phạm vi**: Giai đoạn 1–6 (Audit, Tabular Baselines, GNN Architecture/Loss/Message-Passing, Multi-Model Fusion & Leak-Free Temporal OOF Stacking)
- **Quy tắc chống rò rỉ (Anti-Leakage Protocol)**:
  - Giữ nguyên tuyệt đối phân chia thời gian: **Train `time_step <= 30`** (`26.905` nút có nhãn), **Validation `31–34`** (`2.989` nút có nhãn), **Test `>= 35`** (`16.670` nút có nhãn).
  - Mọi siêu tham số, kiến trúc GNN, tiền xử lý, trọng số kết hợp (`alpha` / simplex weights), bộ học tầng hai (OOF meta-learner) và ngưỡng phân loại (`p*`) đều được **chọn hoàn toàn trên tập `Train + Validation (t <= 34)`**.
  - Không chỉnh sửa dữ liệu gốc, không ghi đè `checkpoints/` cũ, không thay đổi bất kỳ kết quả hay bundle XAI Tuần 3–6 nào.

---

## 1. Tóm Tắt Kết Quả Nổi Bật (Executive Summary)

| Nhóm mô hình / Cấu hình | Quy tắc chọn | Val F1 (`31–34`) | Val PR-AUC | Test Precision | Test Recall | Test Illicit F1 (`35–49`) | Test PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RF AF Tham chiếu (Tuần 3, 1 seed=42)** | Tham chiếu cũ | `0.9742` | `0.9923` | `0.8678` | `0.7211` | `0.7877` | `0.7909` |
| **RF AF Tham chiếu (Đánh giá đủ 5 seeds)** | Tham chiếu 5 seeds | `0.9747 ± 0.0011` | `0.9910` | `0.8412 ± 0.0198` | `0.7245 ± 0.0021` | `0.7784 ± 0.0080` | `0.7870 ± 0.0025` |
| **XGBoost AF Tham chiếu (Tuần 3)** | Tham chiếu cũ | `0.9725 ± 0.0000` | `0.9937` | `0.7950 ± 0.0000` | `0.7341 ± 0.0000` | `0.7633 ± 0.0000` | `0.7953 ± 0.0000` |
| **GraphSAGE AF Tham chiếu (Temporal v2, 5 seeds)** | Tham chiếu cũ | `0.8199 ± 0.0130` | `—` | `0.5106 ± 0.0666` | `0.5411 ± 0.0449` | `0.5207 ± 0.0121` | `0.5412 ± 0.0214` |
| **GAT AF Tham chiếu (Temporal v2, 5 seeds)** | Tham chiếu cũ | `0.7994 ± 0.0097` | `0.8791` | `0.5932 ± 0.0493` | `0.5066 ± 0.0269` | `0.5458 ± 0.0327` *(0.5380 v1)* | `0.5750 ± 0.0376` |
| **Late Fusion RF + GAT Tham chiếu (5 seeds)** | Tham chiếu cũ | `0.9761 ± 0.0010` | `0.9914` | `0.8884 ± 0.0580` | `0.7230 ± 0.0050` | `0.7964 ± 0.0227` | `0.7905 ± 0.0010` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **RF Tuned (`NoTS, depth=None, cw=1:3`, 5 seeds)** | Chọn trên `t <= 34` | `0.9743 ± 0.0008` | `0.9915` | `0.8598 ± 0.0481` | `0.7272 ± 0.0055` | `0.7873 ± 0.0167` | `0.7882 ± 0.0007` |
| **RF Tuned + Train-Prior Threshold (5 seeds)** | Hiệu chỉnh prior `π_train` | `0.9735 ± 0.0013` | `0.9915` | `0.9262 ± 0.0521` | `0.7184 ± 0.0080` | **`0.8084 ± 0.0153`** | `0.7882 ± 0.0007` |
| **XGBoost Tuned (`NoTS, spw=2, d=8, reg`, 5 seeds)** | Chọn trên `t <= 34` | `0.9733 ± 0.0015` | `0.9919` | `0.8245 ± 0.0152` | `0.7276 ± 0.0015` | `0.7730 ± 0.0069` | `0.7952 ± 0.0012` |
| **BiDir-GraphSAGE Improved (5 seeds)** | Chọn trên `t <= 34` | **`0.9065 ± 0.0033`** | `0.9470` | `0.6220 ± 0.0392` | `0.5247 ± 0.0082` | **`0.5687 ± 0.0176`** *(+0.0480)* | `0.5048 ± 0.0704` |
| **BiDir-GAT Improved (5 seeds)** | Chọn trên `t <= 34` | **`0.8821 ± 0.0259`** | `0.9411` | `0.7040 ± 0.0900` | `0.5202 ± 0.0170` | **`0.5957 ± 0.0281`** *(+0.0577)* | `0.5276 ± 0.0831` |
| **Temporal OOF Stacking (RF+XGB+SAGE+GAT, 5 seeds)** | Causal OOF `11–30` | `0.9791 ± 0.0011` | `0.9929` | `0.8867 ± 0.0149` | `0.7243 ± 0.0008` | `0.7973 ± 0.0060` *(0.8055 priorAdj)* | **`0.8005 ± 0.0016`** *(Cao nhất)* |
| **Fusion RF + BiDir-GAT Improved (5 seeds)** | Chọn `α, p*` trên Val | `0.9812 ± 0.0014` | `0.9937` | `0.9455 ± 0.0212` | `0.7232 ± 0.0076` | **`0.8194 ± 0.0038`** | `0.7952 ± 0.0014` |
| **Fusion RF + BiDir-GraphSAGE Improved (5 seeds)** | Chọn `α, p*` trên Val *(Hạng #6/16 Val; Test-best)* | `0.9807 ± 0.0006` | `0.9922` | `0.9721 ± 0.0110` | `0.7145 ± 0.0098` | **`0.8235 ± 0.0038`** *(Cao nhất Test)* | `0.7919 ± 0.0023` |
| **★ Tri-Fusion RF + XGB + BiDir-SAGE (5 seeds)** | **Mô hình chính thức chọn bởi Val (#1/16)** | **`0.9848 ± 0.0006`** | **`0.9935`** | **`0.9290 ± 0.0278`** | **`0.7261 ± 0.0042`** | **`0.8149 ± 0.0092`** | `0.7938 ± 0.0020` |

---

## 2. Giai Đoạn 1 — Kết Quả Audit Dữ Liệu, Split & Nguyên Nhân Gốc Rễ

Kiểm tra tự động bằng script `stage1_audit.py` (lưu tại `stage1_audit_summary.json`) xác nhận:
1. **Tính toàn vẹn của Split và Nhãn**:
   - Không có giá trị `NaN`/`Inf`. Ánh xạ lớp nhất quán: `class '1' -> 1 (Illicit)`, `class '2' -> 0 (Licit)`, `'unknown' -> -1` (loại khỏi hàm loss và chỉ số đánh giá, chỉ giữ làm nút trung gian truyền tin trong cùng time step).
   - **0 cạnh xuyên bước thời gian (`cross_timestep_edges_count = 0`)**: Mọi cạnh trong số `234.355` cạnh có hướng đều nối hai giao dịch có cùng `time_step`. Do đó giao thức temporal prefix (`<= 30` cho Train, `<= 34` cho Val, từng bước `35..49` cho Test) hoàn toàn không rò rỉ tương lai.

2. **Bốn điểm nghẽn kỹ thuật quan trọng phát hiện qua Audit**:
   - **Điểm nghẽn 1 — Cột 0 của ma trận đặc trưng `X` (`166` chiều) chính là chỉ số thời gian `time_step`**:
     Trong `data_loader.py`, `selected_cols = ['time_step', 'f_0', ..., 'f_164']`. Khi chuẩn hóa `StandardScaler` trên `Train (1..30)`, đặc trưng cột 0 nằm trong `[-1.37, +1.84]` ở Train nhưng trượt đơn điệu ra ngoài phân phối tới `[+1.95, +2.28]` ở Validation và **`[+2.40, +3.94]` ở Test**, gây nhiễu độ chệch tuyến tính cho các tầng GNN.
   - **Điểm nghẽn 2 — Bùng nổ ngoại lai (Heavy-Tailed Outliers) lên tới `694.5σ` ở Test**:
     Dưới `StandardScaler` fit trên Train, `9.80%` nút Validation và **`20.27%` nút Test** có ít nhất một đặc trưng vượt ngưỡng `|z| > 10` (cực đại `232.3σ` ở Val và **`694.5σ` ở Test**). Cây quyết định (RF/XGB) bất biến với phép biến đổi đơn điệu nên miễn nhiễm, nhưng mạng nơ-ron đồ thị (GNN) bị biến dạng tích vô hướng nghiêm trọng nếu không nén mượt ngoại lai (`arcsinh`).
   - **Điểm nghẽn 3 — Điểm mù truyền tin một chiều (`31.24%` nút có `in_degree == 0`) trên đồ thị đồng chất `94.72%`**:
     Trên `Train + Validation (t <= 34)`, tỷ lệ đồng nhãn qua cạnh (edge homophily) đạt tới **`94.72%`**. Tuy nhiên, **`31.24%` giao dịch có nhãn có bậc vào `in_degree == 0`** (chỉ có cạnh đi ra), trong khi tỷ lệ cô lập vô hướng là **`0.00%`**. Các lớp PyG mặc định (`GCNConv`, `SAGEConv`, `GATConv`) chỉ truyền tin theo chiều `source -> target`, khiến gần 1/3 giao dịch không nhận được bất kỳ thông tin lân cận nào.
   - **Điểm nghẽn 4 — Lệch xác suất tiền nghiệm lớp (Prior Shift) giữa Train, Validation và Test**:
     - `Train (1–30)`: `2.954 / 26.905` = **`10.98%` Illicit**
     - `Validation (31–34)`: `508 / 2.989` = **`17.00%` Illicit** *(cao gấp `1.55x` Train!)*
     - `Test (35–49)`: `1.083 / 16.670` = **`6.50%` Illicit** *(trong đó bước `35–42` là `9.16%`, sau sự kiện đóng cửa chợ đen AlphaBay ở bước `43–49` sụt xuống chỉ còn `2.53%`)*.
     Do Validation có tỷ lệ Illicit đột biến `17.00%`, việc tối ưu trực tiếp F1 không trọng số trên Validation có xu hướng chọn ngưỡng `p*` hơi thấp (ưu tiên Recall, ít phạt False Positive trên lớp Licit), làm tăng báo động giả khi tỷ lệ Illicit quay về mức bình thường (`~6.5%–11%`).

---

## 3. Giai Đoạn 2 — Cải Thiện Baseline Tabular (RF, XGBoost, Calibration & P/R Tradeoff)

Để tránh hiện tượng bão hòa trên tập Validation nhỏ (`31–34`, nơi F1 đạt `~0.974`), quá trình chọn siêu tham số tại `stage2_baselines.py` kết hợp **Official Validation F1 (`31–34`)** và **Forward-Horizon Temporal CV bên trong `t <= 34`** (`Train 1..18 -> Tune 19..22 -> Eval 23..30` và `Train 1..22 -> Tune 23..26 -> Eval 27..34`), tuyệt đối không chạm tới `Test >= 35`:

1. **Random Forest (`9` cấu hình thử nghiệm)**:
   - Loại bỏ cột `time_step` không dừng (`165` đặc trưng dừng `f_0..f_164`), mở độ sâu cây `max_depth=None` với `n_estimators=400` và trọng số lớp vừa phải `class_weight={0: 1.0, 1: 3.0}` (`RF_NoTS_dNone_cw3`) đạt điểm tổng hợp cao nhất trên `t <= 34` (`Selection_Composite_Val = 0.8583` so với `0.8497` của RF Tuần 3).
   - Qua **5 seeds**, `RF_Tuned` nâng Test F1 trung bình từ `0.7784 ± 0.0080` (RF Tuần 3 chạy đủ 5 seeds) lên **`0.7873 ± 0.0167`** (`Precision = 0.8598`, `Recall = 0.7272`).
   - Khi áp dụng thêm **hiệu chỉnh ngưỡng theo tỷ lệ lớp lịch sử của Train (`π_train = 10.98%` vs `π_val = 17.00%`, hệ số phạt FP `w_licit = 1.6602` tính hoàn toàn từ Train & Val)**, `14_RF_Tuned_TrainPriorThresh` giảm trung bình hơn một nửa số báo động giả (`FP` giảm từ `131.0` xuống `64.6`), đẩy Test F1 trung bình 5 seeds của riêng RF lên **`0.8084 ± 0.0153`** (`Precision = 0.9262`, `Recall = 0.7184`).

2. **XGBoost (`9` cấu hình điều chuẩn & cân bằng lớp)**:
   - Cấu hình gốc Tuần 3 dùng `scale_pos_weight = 8.11` không điều chuẩn gây ra `205` ca báo động giả (`Test Precision = 0.7950`, `Test F1 = 0.7633`).
   - Giảm `scale_pos_weight` về `2.0` kết hợp điều chuẩn (`max_depth=8, lr=0.04, subsample=0.85, colsample_bytree=0.60, min_child_weight=4, reg_alpha=0.5, reg_lambda=3.5`, bỏ `time_step` — cấu hình `XGB_NoTS_spw2_d8_reg` thắng trên `t <= 34`) nâng `Val F1` lên `0.9733 ± 0.0015`, giảm `37` ca báo động giả trên Test (`Precision` tăng `+2.95%` lên `0.8245`), nâng Test F1 lên **`0.7730 ± 0.0069`** và giữ khả năng xếp hạng rất mạnh (**`Test PR-AUC = 0.7952`**, `Test ROC-AUC = 0.9356`).

3. **Kiểm tra Hiệu chuẩn xác suất (Temporal Calibration trên Validation)**:
   - Đã thử nghiệm `CalibratedClassifierCV` (`sigmoid` / Platt scaling và `isotonic`) với `TimeSeriesSplit(n_splits=4)` bên trong `Train (1..30)`.
   - **Phát hiện thực nghiệm quan trọng**: Trên dữ liệu chuỗi thời gian biến đổi nhanh như Elliptic, `CalibratedClassifierCV` với `TimeSeriesSplit` làm giảm mạnh `Val F1` từ `0.9744` xuống `0.7583` (RF) và từ `0.9733` xuống `0.7486` (XGB). Nguyên nhân là các fold đầu của `TimeSeriesSplit` chỉ được huấn luyện trên các phân đoạn rất ngắn đầu chuỗi (`t = 1..6`, `1..12`) nên bị lạc hậu nghiêm trọng khi dự đoán ở `t > 30`. Vì vậy quy trình chọn mô hình bằng Validation giữ nguyên xác suất gốc (`uncalibrated`, vốn đã có `Val Brier = 0.0104` và `ECE = 0.0185` rất tốt trên XGBoost điều chuẩn).

4. **Phân tích Đánh đổi Precision / Recall (Precision-Recall Tradeoff)**:
   - Trên cả Validation (`stage2_val_pr_tradeoff.csv`) và Test, Recall của mọi mô hình cây và GNN đều bão hòa tự nhiên quanh ngưỡng `~0.72–0.73` trên toàn tập Test (tương ứng `~0.86` trước bước 43). Việc hạ thấp ngưỡng `p*` dưới `0.38` hầu như **không thu thêm được True Positives sau bước 43**, nhưng làm tăng vọt False Positives, kéo F1 giảm mạnh. Ngược lại, giữ ngưỡng quyết định chặt (`0.42–0.50` nhờ kết hợp GNN hai chiều hoặc hiệu chỉnh prior `π_train`) bảo toàn `Recall ~ 0.72` trong khi nâng `Precision` từ `84%` lên **`93%–97%`**.

---

## 4. Giai Đoạn 3 — Cải Thiện Kiến Trúc & Huấn Luyện GNN

Tại `stage3_gnn.py`, chúng tôi khảo sát có kiểm soát **12 cấu hình GNN** trên GPU (xem đầy đủ tại `stage3_gnn_validation_ablation.csv`) với 4 cải tiến cốt lõi:
1. **Tiền xử lý dừng & chống nhiễu ngoại lai**: Bỏ cột `time_step` (`165` chiều) + nén mượt `z_clipped = 5 * arcsinh(z / 5)` (chỉ fit `StandardScaler` trên `Train <= 30`).
2. **Truyền tin hai chiều có phân biệt hướng dòng tiền (`DirectionalResGNN` — `BiDir`)**: Tách riêng tích chập theo chiều tiền đi vào (`conv_fwd` trên `edge_index`) và chiều tiền đi ra (`conv_rev` trên `flip(edge_index)`) trong từng temporal prefix hợp lệ, giải cứu hoàn toàn `31.24%` nút có `in_degree == 0`.
3. **Chuẩn hóa `LayerNorm` + Kiểm tra Ablation `Gated Ego-Skip Residual` (`use_residual=True` vs `False`) + `Dropout (0.35–0.45)`**:
   - Đáng chú ý, trên Validation (`t <= 34`), cấu hình **`SAGE_Improved` thắng cuộc là `SAGE_NoTS_Clip_BiDir_NoRes_CE25` (`use_residual=False`)** — bản thân lớp `SAGEConv` đã có trọng số gốc nội tại (`root_weight=True`) nên việc tắt cổng `ego_skip` ngoài giúp học cấu trúc lân cận 2 chiều tốt hơn (`Selection_Composite_Val = 0.8145` so với `0.8043` khi bật `use_residual=True`), trong khi **`GAT_Improved` thắng cuộc (`GAT_NoTS_Clip_BiDir_Res_Focal25_do35`) sử dụng `use_residual=True`**.
4. **Đối sánh `Weighted Cross-Entropy` và `Focal Loss`** ở các mức trọng số lớp hợp lý (`w = 1.5, 2.5` so với `8.11`).

### Kết quả Ablation GNN trên Validation (`31–34`) & Forward-Horizon (`26–34`, Seed 42):
- **GraphSAGE**:
  - Tham chiếu v2 (`166` chiều, 1 chiều cạnh, Focal `w=8.11`): `Val F1 = 0.8250`, `Fwd(26–34) F1 = 0.6643`.
  - Bỏ `time_step` + nén ngoại lai + CE(`w=2.5`), vẫn 1 chiều cạnh: `Val F1 = 0.8379`, `Fwd(26–34) F1 = 0.6521`.
  - **Bật truyền tin 2 chiều (`BiDir`, `use_residual=False` — `SAGE_NoTS_Clip_BiDir_NoRes_CE25`)**: `Val F1` vọt lên **`0.9098`** (`+0.0719`), `Val PR-AUC = 0.9616`, `Fwd(26–34) F1 = 0.7192` (`+0.0671`).
- **GAT**:
  - Tham chiếu v2 (`166` chiều, 1 chiều cạnh, Focal `w=8.11`): `Val F1 = 0.7717`, `Fwd(26–34) F1 = 0.6277`.
  - Bỏ `time_step` + nén ngoại lai, 1 chiều cạnh: `Val F1 = 0.8447`, `Fwd(26–34) F1 = 0.6425`.
  - **Bật truyền tin 2 chiều + Gated Residual + Moderate Focal(`w=2.5, γ=1.5, dropout=0.35`)**: `Val F1` vọt lên **`0.9126`** (`+0.1409`), `Fwd(26–34) F1 = 0.7063`.

### Kết quả 5 Seeds (`42, 100, 777, 999, 2024`) của 2 GNN thắng cuộc:
- **`05_GraphSAGE_Improved`**: `Val F1 = 0.9065 ± 0.0033` | **`Test F1 = 0.5687 ± 0.0176`** (tăng **`+0.0480`** so với GraphSAGE v2 `0.5207 ± 0.0121`; `Test Precision` tăng từ `0.5106` lên `0.6220`).
- **`06_GAT_Improved`**: `Val F1 = 0.8821 ± 0.0259` | **`Test F1 = 0.5957 ± 0.0281`** (tăng **`+0.0577`** so với tham chiếu `0.5380` và **`+0.0499`** so với GAT v2 `0.5458 ± 0.0327`; đạt tới `0.6206` ở Seed 100 với `Precision = 0.7931`).

---

## 5. Giai Đoạn 4 & 5 — Kết Hợp Đa Mô Hình (Fusion, OOF Stacking) & Đánh Giá Toàn Diện

Tại `stage4_5_fusion_and_eval.py`, tất cả trọng số pha trộn và ngưỡng quyết định đều được khóa trên `Train + Validation (t <= 34)` cho từng seed trong 5 seeds:

### 5.1. So sánh chi tiết các phương pháp Fusion & Stacking (Trung bình ± Độ lệch chuẩn 5 Seeds)

| Mã cấu hình | Phương pháp kết hợp | Val F1 (`31–34`) | Val PR-AUC | Test Precision | Test Recall | Test F1 (`35–49`) | Test PR-AUC | Trung bình `TP / FP / FN` trên Test |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `07_Fusion_RF_GAT_Improved` | `(1-α)RF + α·BiDir-GAT` | `0.9812 ± 0.0014` | `0.9937` | `0.9455 ± 0.0212` | `0.7232 ± 0.0076` | **`0.8194 ± 0.0038`** | `0.7952 ± 0.0014` | `783.2 / 45.6 / 299.8` |
| `08_Fusion_RF_GraphSAGE_Improved` | `(1-α)RF + α·BiDir-SAGE` | `0.9807 ± 0.0006` | `0.9922` | **`0.9721 ± 0.0110`** | `0.7145 ± 0.0098` | **`0.8235 ± 0.0038`** | `0.7919 ± 0.0023` | `773.8 / 22.4 / 309.2` |
| `09_Fusion_RF_XGBoost_Tuned` | `(1-α)RF + α·XGB` | `0.9794 ± 0.0008` | `0.9934` | `0.8767 ± 0.0230` | `0.7252 ± 0.0015` | `0.7937 ± 0.0087` | `0.7928 ± 0.0012` | `785.4 / 111.0 / 297.6` |
| `10_Fusion_XGBoost_GAT_Improved` | `(1-α)XGB + α·BiDir-GAT` | `0.9809 ± 0.0011` | `0.9913` | `0.8967 ± 0.0126` | `0.7234 ± 0.0031` | `0.8007 ± 0.0036` | `0.7964 ± 0.0027` | `783.4 / 90.4 / 299.6` |
| `11_TriFusion_RF_XGB_GAT` | Simplex `RF + XGB + GAT` | `0.9838 ± 0.0009` | **`0.9942`** | `0.9142 ± 0.0504` | `0.7241 ± 0.0066` | `0.8075 ± 0.0160` | `0.7964 ± 0.0015` | `784.2 / 76.0 / 298.8` |
| **`12_TriFusion_RF_XGB_SAGE` ★** | **Simplex `RF + XGB + SAGE`** | **`0.9848 ± 0.0006`** | `0.9935` | `0.9290 ± 0.0278` | `0.7261 ± 0.0042` | **`0.8149 ± 0.0092`** | `0.7938 ± 0.0020` | `786.4 / 60.8 / 296.6` |
| `13_Temporal_OOF_Stacking_4Models` | Log-odds OOF `steps 11–30` | `0.9791 ± 0.0011` | `0.9929` | `0.8867 ± 0.0149` | `0.7243 ± 0.0008` | `0.7973 ± 0.0060` | **`0.8005 ± 0.0016`** | `784.4 / 100.4 / 298.6` |
| `16_Temporal_OOF_Stacking_PriorAdj` | OOF Stacking + `π_train` Thresh | `0.9786 ± 0.0014` | `0.9929` | `0.9167 ± 0.0183` | `0.7186 ± 0.0044` | **`0.8055 ± 0.0052`** | **`0.8005 ± 0.0016`** | `778.2 / 71.0 / 304.8` |

> **Giải thích cơ chế bổ trợ giữa Tree Models và Bidirectional GNN**:
> - Tổ hợp chỉ dùng cây (`09_Fusion_RF_XGBoost_Tuned`) đạt `Test F1 = 0.7937 ± 0.0087` (`111.0` ca báo động giả `FP`), vì cả RF và XGBoost đều nhìn trên cùng một vector đặc trưng phẳng và mắc lỗi báo động giả trên cùng một nhóm nút.
> - Ngược lại, khi pha trộn `RF` (hoặc `RF + XGBoost`) với `20%–30%` xác suất từ **`BiDir-GraphSAGE` / `BiDir-GAT`**, GNN đóng vai trò bộ lọc đồng thuận cấu trúc đồ thị 2 chiều (nơi homophily đạt `94.72%`): những giao dịch hợp pháp có đặc trưng cục bộ bất thường nhưng nằm hoàn toàn trong cụm lân cận hợp pháp được GNN kéo xác suất xuống dưới ngưỡng, giúp **cắt giảm báo động giả `FP` từ `148.6` (RF gốc) xuống chỉ còn `60.8` (`12_TriFusion_RF_XGB_SAGE`), `45.6` (`07_Fusion_RF_GAT_Improved`) và `22.4` (`08_Fusion_RF_GraphSAGE_Improved`)** trên tổng số `15.587` giao dịch hợp pháp của tập Test!

### 5.2. Ma trận nhầm lẫn (Confusion Matrix) tiêu biểu của Mô hình được chọn bởi Validation (`12_TriFusion_RF_XGB_SAGE`)

Trung bình qua 5 seeds (và chi tiết từng seed tại `stage4_5_all_seeds_evaluation.csv`):
- **Trên tập Validation (`31–34`, `2.989` giao dịch: `2.481` Licit, `508` Illicit)**:
  - `TN = 2476.0`, `FP = 5.0`, `FN = 10.4`, `TP = 497.6` (`Precision = 99.01%`, `Recall = 97.95%`, `Val F1 = 0.9848 ± 0.0006`).
- **Trên tập Test (`35–49`, `16.670` giao dịch: `15.587` Licit, `1.083` Illicit)**:
  - `TN = 15526.2`, `FP = 60.8`, `FN = 296.6`, `TP = 786.4` (`Precision = 92.90%`, `Recall = 72.61%`, `Test F1 = 0.8149 ± 0.0092`).
  - Ở 3/5 seeds (`Seed 100`, `Seed 777`, `Seed 2024`), `12_TriFusion_RF_XGB_SAGE` đạt `Test F1 = 0.8209`, `0.8225`, `0.8200`.

### 5.3. Phân tích Hiệu năng Theo Từng Bước Thời Gian (`35 → 49`) & Chuyển Đổi Chế Độ Hoạt Động Từ Bước 43 (Đủ 5 Seeds)

Bảng thống kê đầy đủ **Trung bình ± Độ lệch chuẩn qua cả 5 seeds (`42, 100, 777, 999, 2024`)** trước và sau bước 43 (lưu tại `verification/regime_drift_5seeds_summary.csv`; tệp `stage5_regime_drift_summary.csv` gốc chỉ ghi nhận Seed 42):

| Mô hình (Trung bình ± Std `5 seeds`) | Giai đoạn Trước Drift (`Steps 35–42`, `914` Illicit) | | | Giai đoạn Sau Drift (`Steps 43–49`, `169` Illicit) | | |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| | **Precision** | **Recall** | **Illicit F1 (PR-AUC)** | **Precision** | **Recall** | **Illicit F1 (PR-AUC)** |
| `01_RF_W3_Baseline` | `0.9201 ± 0.0089` | `0.8558 ± 0.0021` | `0.8868 ± 0.0039` (`0.9115`) | `0.0299 ± 0.0086` | `0.0142 ± 0.0032` | `0.0191 ± 0.0046` (`0.0376`) |
| `03_RF_Tuned` | `0.9291 ± 0.0270` | `0.8584 ± 0.0065` | `0.8921 ± 0.0090` (`0.9114`) | `0.0473 ± 0.0236` | `0.0178 ± 0.0000` | `0.0250 ± 0.0029` (`0.0413`) |
| `05_GraphSAGE_Improved` | `0.6716 ± 0.0355` | `0.6182 ± 0.0096` | `0.6433 ± 0.0161` (`0.5924`) | `0.0483 ± 0.0221` | `0.0189 ± 0.0026` | `0.0268 ± 0.0059` (`0.0648`) |
| `06_GAT_Improved` | `0.7322 ± 0.0818` | `0.6147 ± 0.0198` | `0.6660 ± 0.0301` (`0.6129`) | `0.0485 ± 0.0430` | `0.0095 ± 0.0053` | `0.0153 ± 0.0087` (`0.0645`) |
| `07_Fusion_RF_GAT_Improved` | `0.9630 ± 0.0119` | `0.8540 ± 0.0086` | `0.9052 ± 0.0009` (`0.9164`) | `0.1771 ± 0.0753` | `0.0154 ± 0.0032` | `0.0277 ± 0.0048` (`0.0483`) |
| **`08_Fusion_RF_GraphSAGE_Improved`** *(Test-best)* | **`0.9825 ± 0.0052`** | `0.8435 ± 0.0116` | **`0.9077 ± 0.0047`** (`0.9143`) | **`0.2812 ± 0.0948`** | `0.0166 ± 0.0026` | **`0.0310 ± 0.0046`** (`0.0492`) |
| **`12_TriFusion_RF_XGB_SAGE` ★** *(Val Winner)* | `0.9588 ± 0.0134` | **`0.8571 ± 0.0049`** | **`0.9051 ± 0.0045`** (`0.9158`) | `0.1178 ± 0.0481` | **`0.0178 ± 0.0000`** | `0.0303 ± 0.0021` (`0.0463`) |

- **Ý nghĩa khoa học rất rõ ràng**:
  - Trong suốt **8 bước thời gian liên tiếp từ `35` đến `42`** (`~16` tuần giao dịch tương lai sau tập Train), các mô hình cải tiến hoạt động ổn định qua cả 5 seeds: `12_TriFusion_RF_XGB_SAGE` đạt **`Illicit F1 = 0.9051 ± 0.0045`** và `08_Fusion_RF_GraphSAGE_Improved` đạt **`Illicit F1 = 0.9077 ± 0.0047`** (giảm báo động giả trung bình giai đoạn `35–42` từ `68.0` xuống chỉ còn `13.8` nút).
  - Từ **`Step 43` đến `49`**, xuất hiện cú sốc dịch chuyển phân phối nghiêm trọng (`severe regime shift`, thường được cộng đồng nghiên cứu ghi nhận trùng khớp thời điểm đóng cửa chợ đen AlphaBay dù dữ liệu gốc ẩn danh), khiến mọi mô hình huấn luyện tĩnh trên `t <= 30` chỉ bắt được trung bình `2.6–3.0 / 169` giao dịch Illicit (đặc biệt `08_Fusion_RF_GraphSAGE_Improved` kìm hãm báo động giả giai đoạn `43–49` xuống chỉ còn `8.6` nút trung bình so với `80.6` của `RF_W3_Baseline`). Với `~166` ca `FN` sau bước 43 và `~131` ca `FN` trước bước 43 (`TP ≈ 786`), trần lý thuyết tuyệt đối khi `FP = 0` là `F1 ≈ 0.841`. Do đó mức `F1 = 0.8149 – 0.8235` đã tiệm cận sát giới hạn thông tin của bài toán huấn luyện tĩnh không cập nhật nhãn mới (`online/continual learning`).

---

## 6. Lựa Chọn Mô Hình Cuối Cùng, Tính Ổn Định Qua Seeds & Giới Hạn Đánh Giá

### 6.1. Phân tách rõ Mô hình chính thức chọn bằng Validation và Mô hình có Test F1 quan sát cao nhất
- **Mô hình chính thức được chọn bằng Validation (`Official Validation-Selected Model` — Hạng #1/16 trên Val F1)**: **`12_TriFusion_RF_XGB_SAGE`** (`RF_Tuned + XGBoost_Tuned + BiDir-GraphSAGE_Improved`, chọn trọng số simplex và ngưỡng hoàn toàn trên Validation).
  - **Lý do chọn**: Đạt **`Validation Illicit F1` cao nhất toàn bộ 16 cấu hình nghiên cứu (`0.9848 ± 0.0006`)** kèm `Val PR-AUC = 0.9935 ± 0.0006`, hoàn toàn không dựa vào điểm Test.
  - **Hiệu năng kiểm chứng trên Test**: Đạt **`Test Illicit F1 = 0.8149 ± 0.0092`** và **`Test PR-AUC = 0.7938 ± 0.0020`**.
- **Mô hình có Test F1 quan sát cao nhất (`Highest Observed Test F1` — Post-hoc Pairwise Comparison)**: **`08_Fusion_RF_GraphSAGE_Improved`** (`(1-α)·RF_Tuned + α·BiDir-GraphSAGE_Improved`).
  - **Vị trí trên Validation**: Đạt `Val F1 = 0.9807 ± 0.0006` (**đứng thứ 6/16 tổng thể** và **thứ 5/13** trong nhóm ngưỡng chuẩn không trọng số trên Validation).
  - **Hiệu năng quan sát trên Test**: Đạt **`Test Illicit F1 = 0.8235 ± 0.0038`** (`Precision = 0.9721 ± 0.0110`, `Recall = 0.7145 ± 0.0098`, `PR-AUC = 0.7919 ± 0.0023`). Chúng tôi giữ nguyên `12_TriFusion_RF_XGB_SAGE` làm mô hình chính thức theo quy tắc Validation và báo cáo `08_Fusion_RF_GraphSAGE_Improved` minh bạch như kết quả hậu nghiệm cao nhất của kiến trúc 2 mô hình.
- **Ghi nhận bổ sung cho bài toán ưu tiên xếp hạng (`PR-AUC`)**: **`13_Temporal_OOF_Stacking_4Models`** đạt **`Test PR-AUC = 0.8005 ± 0.0016`** (`Test ROC-AUC = 0.9400`).

### 6.2. Đánh giá: Có cải thiện thật hay không & Tính ổn định qua Seeds?
**Có — cải thiện vừa có ý nghĩa định lượng rõ rệt vừa có cơ sở cơ học vững chắc**:
1. **Cải thiện GNN độc lập**: Giải quyết đúng điểm mù `31.24%` nút `in_degree = 0` và nhiễu ngoại lai `694σ` giúp `GAT` tăng từ `0.5380 / 0.5458` lên **`0.5957 ± 0.0281`** (`+5.0` đến `+5.8` điểm F1) và `GraphSAGE` tăng từ `0.5207` lên **`0.5687 ± 0.0176`** (`+4.8` điểm F1).
2. **Cải thiện Fusion và Độ ổn định qua 5 Seeds**:
   - So với `RF + GAT Late Fusion` tham chiếu (`0.7964 ± 0.0227`, có 1/5 seed tụt xuống dưới RF), `07_Fusion_RF_GAT_Improved` nâng F1 lên **`0.8194 ± 0.0038`** (`+2.30` điểm F1, giảm độ lệch chuẩn **6 lần** từ `0.0227` xuống `0.0038`, **5/5 seeds đều vượt xa RF**).
   - Mô hình được chọn bởi Validation (`12_TriFusion_RF_XGB_SAGE`) đạt **`0.8149 ± 0.0092`** (`+1.85` điểm F1 so với Fusion tham chiếu, `+2.72` điểm so với RF seed 42, và **`+3.66` điểm** so với trung bình 5 seeds của RF tham chiếu `0.7784 ± 0.0080`, thắng trên cả 5/5 seeds).
3. **Cải thiện PR-AUC**: `Temporal OOF Stacking` nâng `Test PR-AUC` từ `0.7909` (RF) / `0.7905` (Fusion cũ) lên **`0.8005 ± 0.0016`**.

### 6.3. Các giới hạn của đánh giá (Methodological Limitations)
1. **Tính chất tái sử dụng tập Test lịch sử (`Test-Set Reuse`) & Thiên lệch bội số (`Multiplicity / Post-hoc Bias`)**: Tập Test (`time_step 35–49`) của Elliptic đã từng được đánh giá ở các giai đoạn trước của dự án (Tuần 3–6), và bảng Stage 4–5 đánh giá đồng thời 16 biến thể trên tập Test. Việc lưu trữ đầy đủ 100% binary checkpoints cho 5 seeds chỉ đảm bảo tính tái lập kỹ thuật (`Artifact Reproducibility`), **không** loại bỏ thiên lệch hậu nghiệm khi nêu bật cấu hình đứng thứ 6/16 trên Validation (`08_Fusion_RF_GraphSAGE_Improved`, `Test F1 = 0.8235`).
2. **Hiện tượng bão hòa và lệch tỷ lệ lớp trên tập Validation (`31–34`)**: Tập Validation chỉ gồm 4 bước thời gian (`2.989` giao dịch có nhãn) với tỷ lệ Illicit cao bất thường (`17.00%`) và điểm F1 tiệm cận `0.985` (chênh lệch giữa hạng #1 trên Validation `12_TriFusion` [`Val F1 = 0.9848`, `Test F1 = 0.8149`] và hạng #6/16 trên Validation `08_Fusion_RF_GraphSAGE` [`Val F1 = 0.9807`, `Test F1 = 0.8235`] chỉ tương đương `~4` giao dịch lỗi trên `2.989` giao dịch).
3. **Giả định `Snapshot-Transductive` trong cùng bước thời gian & Giới hạn huấn luyện tĩnh (`Step >= 43`)**: Bên trong mỗi bước thời gian `t`, đồ thị hai chiều giả định toàn bộ snapshot 2 tuần đã quan sát xong (phù hợp phân tích lô hậu kiểm AML, không áp dụng cho mempool tức thời). Đồng thời không một mô hình tĩnh nào chỉ học từ `t <= 30` có thể khôi phục Recall ở giai đoạn `43–49` nếu thiếu cơ chế cập nhật nhãn định kỳ (`continual learning`).

---

## 7. Danh Mục Tệp Kết Quả, Binary Checkpoints & Verified Model Bundles (`results/performance_improvement/`)

- `stage1_audit.py` & `stage1_audit_summary.json` — Kiểm tra split, tỷ lệ lớp, ngoại lai z-score và homophily đồ thị.
- `stage2_baselines.py`, `tabular_artifacts/` (`StandardScaler_NoTS_train30.joblib`, `StandardScaler_NoTS_seed*.joblib`, `RF_Tuned_seed*.joblib`, `XGB_Tuned_seed*.joblib` cho đủ 5 seeds), `stage2_tabular_probs.npz` và các bảng CSV Stage 2.
- `stage3_gnn.py`, `gnn_artifacts/` (`SAGE_Improved_seed*.pt`, `GAT_Improved_seed*.pt` cho đủ 5 seeds), `stage3_gnn_probs.npz` và các bảng CSV Stage 3.
- `stage4_5_fusion_and_eval.py`, `stage4_5_all_seeds_evaluation.csv`, `stage4_5_summary_table.csv`, `stage5_per_timestep_breakdown.csv`, `stage5_regime_drift_summary.csv`.
- `finalize_and_verify_bundles.py` & `verified_bundles/` — Hai gói mô hình kiểm chứng độc lập có kiểm tra mã băm SHA256 (`trifusion_rf_xgb_bidir_graphsage/` và `rf_bidir_graphsage/`), cô lập hoàn toàn khỏi `results/week5_xai/` và `results/week6_full_dataset_xai/`.
- `verification/` — Hồ sơ kiểm toán khoa học độc lập (`scientific_audit_report.md`, `verification_summary.json`, `artifact_manifest.csv`, `per_seed_verified_metrics.csv`, `regime_drift_5seeds_summary.csv`, `leakage_checks.csv`, `model_selection_audit.md`, `weber_comparison.md`).
