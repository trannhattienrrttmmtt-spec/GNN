# Báo Cáo Đóng Băng Mô Hình Cuối Cùng & Nghiên Cứu Đối Chứng Vai Trò GNN (`final_ablation_report.md`)

- **Dự án**: `Elliptic-GNN` (`C:\Users\Admin\Elliptic-GNN`)
- **Mã đăng ký nghiên cứu đối chứng**: `elliptic-gnn-final-ablation-v1` ([ablation_config_manifest.json](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/ablation_config_manifest.json))
- **Gói mô hình đóng băng (`results/final_model/`)**:
  - **Mô hình chính thức (`Official Validation-Selected Model`)**: **`A9` / `12_TriFusion_RF_XGB_SAGE`** (`final-tri_fusion-5seeds-8c6b4a519c6a`) — `Validation F1 = 0.9848 ± 0.0006` (#1/16), `Historical Test F1 = 0.8149 ± 0.0092`.
  - **Mô hình đối sánh (`Highest Observed Test F1`)**: **`A7` / `08_Fusion_RF_GraphSAGE_Improved`** (`final-rf_bidir_sage-5seeds-161bc1e2349f`) — `Validation F1 = 0.9807 ± 0.0006` (#6/16), `Historical Test F1 = 0.8235 ± 0.0038`.
  - **Bảo toàn gói XAI cũ**: `week5-xai-af-seed42-26c2e41d0968` ([model_bundle_manifest.json](file:///C:/Users/Admin/Elliptic-GNN/results/week5_xai/verified_models/model_bundle_manifest.json)) giữ nguyên vẹn 100% mã băm SHA256.

---

## 1. Tóm Tắt Kết Luận Khoa Học Trung Thực (Executive Scientific Verdict)

Theo khung phân loại 4 mức độ đã đăng ký trước (Mục 13), thực nghiệm có kiểm soát qua **5 seeds (`42, 100, 777, 999, 2024`, `ddof=1`)** đi đến kết luận trung thực:

> **Kết luận chuẩn xác**: **`GNN CẢI THIỆN RÕ RÀNG TRONG HỆ THỐNG KẾT HỢP VỚI MÔ HÌNH CÂY VÀ TRÊN MIỀN ĐỒ THỊ GẦN (VALIDATION), NHƯNG KHÔNG CẢI THIỆN KHI ĐỨNG ĐỘC LẬP TRÊN CHÂN TRỜI XA CÓ DỊCH CHUYỂN PHÂN PHỐI (HISTORICAL TEST)`** *(tức phân loại tổng quát: **"GNN cải thiện trong các điều kiện xác định rõ về cơ chế"**, trong đó riêng vai trò bổ trợ cho `RF` / `XGBoost` / `RF + XGBoost` đạt mức **"GNN cải thiện rõ ràng trên Validation 5/5 seeds và giảm mạnh báo động giả trên Test"**)*.

Cụ thể:
1. **Trên tập lựa chọn chính thức `Validation (Steps 31–34)`**:
   - Truyền tin một chiều `Forward-only` (`A4`, `Val F1 = 0.8516 ± 0.0180`; bản khớp tham số `A4_PM`, `Val F1 = 0.8556 ± 0.0173`) **không vượt được** mạng nơ-ron không truyền tin `Ego-only` (`A3`, `Val F1 = 0.8596 ± 0.0089`; `A3_PM = 0.8540 ± 0.0210`) do bộ đặc trưng `AF` đã chứa sẵn 72 đặc trưng tổng hợp 1-hop và `31.24%` nút trên toàn đồ thị (`28.81%` trên Validation, tức `861/2.989` nút) có `in_degree = 0` không nhận được tin truyền chiều xuôi.
   - Khi bật **truyền tin hai chiều tách trọng số (`A5` — `BiDir-GraphSAGE`, `use_residual=False`)**, `Validation F1` vọt lên **`0.9065 ± 0.0033`** (**`+0.0550`** so với `A4` cùng `h=128` và **`+0.0510`** so với `A4_PM` cùng ~`227.7k` tham số, thắng tuyệt đối **5/5 seeds**). Đặc biệt trên nhóm nút `in_degree == 0`, `Val F1` nhảy vọt từ `0.7972` (`A4`) lên **`0.9301` (`A5`, `+13.29` điểm F1)**.
   - Khi ghép `BiDir-GraphSAGE` vào bất kỳ hệ thống cây nào, `Validation F1` đều tăng trên **cả 5/5 seeds**:
     - `RF (A1: 0.9743)` $\rightarrow$ `RF + SAGE (A7: 0.9807)`, $\Delta\text{Val F1} = +0.0064 \pm 0.0012$ (`5/5` seeds dương).
     - `XGB (A2: 0.9733)` $\rightarrow$ `XGB + SAGE (A8: 0.9815)`, $\Delta\text{Val F1} = +0.0082 \pm 0.0018$ (`5/5` seeds dương).
     - `RF + XGB (A6: 0.9794)` $\rightarrow$ `Tri-Fusion (A9: 0.9848)`, $\Delta\text{Val F1} = +0.0053 \pm 0.0009$ (`5/5` seeds dương).
2. **Trên tập đối sánh lịch sử `Historical Test (Steps 35–49)`**:
   - **Khi đứng độc lập (`Standalone`)**: `BiDir-GraphSAGE` (`A5`, `Test F1 = 0.5687 ± 0.0176`) **thấp hơn** `Ego-only` (`A3 = 0.5875`, `A3_PM = 0.6202`) và `Forward-only` (`A4 = 0.5935`, `A4_PM = 0.6164`). Quan sát thực nghiệm cho thấy dưới sự dịch chuyển phân phối dài hạn ở `steps 35–49`, dự đoán độc lập của `BiDir-GraphSAGE` tại ngưỡng chọn từ Validation đi kèm số báo động giả cao hơn (`348.2` FP trung bình so với `268.4` FP của `A3`, `305.8` FP của `A4`, `183.4` FP của `A3_PM` và `242.4` FP của `A4_PM`).
   - **Khi kết hợp xác suất với mô hình cây (`Fusion`)**: Ngược lại hoàn toàn với khi đứng độc lập, với trọng số `20%–30%` bên cạnh `RF` / `XGB`, `BiDir-GraphSAGE` hoạt động như **bộ lọc đồng thuận lân cận độ tin cậy cao**: nó kéo xác suất của các giao dịch hợp pháp nằm trong cụm hợp pháp xuống dưới ngưỡng, giúp cắt giảm **`108.6` báo động giả/seed** cho `RF` (`Test F1`: `0.7873` $\rightarrow$ **`0.8235`**, `+0.0362`, thắng `5/5` seeds), cắt giảm **`74.2` báo động giả/seed** cho `XGB` (`0.7730` $\rightarrow$ **`0.8004`**, `+0.0274`, thắng `5/5` seeds), và cắt giảm **`50.2` báo động giả/seed** cho `RF + XGB` (`0.7937` $\rightarrow$ **`0.8149`**, `+0.0213`, thắng `4/5` seeds, riêng Seed 42 giảm nhẹ `-0.0012`).

---

## 2. Kiểm Tra Tái Sử Dụng vs Thí Nghiệm Mới (Phase A & Phase C Matrix)

| Mã | Tên cấu hình | Nguồn gốc | Số tham số GNN | `Val F1` (`31–34`) | `Val PR-AUC` (`31–34`) | `Test Prec` | `Test Rec` | `Test F1` (`35–49`) | `Test PR-AUC` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A1`** | `RF Tuned` (`NoTS, 165d`) | **Tái sử dụng** | — (400 cây) | `0.9743 ± 0.0008` | `0.9915 ± 0.0004` | `0.8598 ± 0.0481` | `0.7272 ± 0.0055` | `0.7873 ± 0.0167` | `0.7882 ± 0.0007` |
| **`A2`** | `XGBoost Tuned` (`NoTS, 165d`) | **Tái sử dụng** | — (450 cây) | `0.9733 ± 0.0015` | `0.9919 ± 0.0008` | `0.8245 ± 0.0152` | `0.7276 ± 0.0015` | `0.7730 ± 0.0069` | `0.7952 ± 0.0012` |
| **`A3`** | `GraphSAGE No-MP` (`EgoOnly h=128`) | **Huấn luyện mới** | `96.450` | `0.8596 ± 0.0089` | `0.8857 ± 0.0112` | `0.6860 ± 0.0836` | `0.5176 ± 0.0192` | `0.5875 ± 0.0259` | `0.5134 ± 0.0526` |
| **`A3_PM`** | `GraphSAGE No-MP Param-Matched` (`h=206`) | **Huấn luyện mới** | `227.529` | `0.8540 ± 0.0210` | `0.8803 ± 0.0150` | `0.7614 ± 0.0633` | `0.5248 ± 0.0087` | `0.6202 ± 0.0171` | `0.5629 ± 0.0380` |
| **`A4`** | `GraphSAGE Forward-Only` (`h=128`) | **Huấn luyện mới** | `129.218` | `0.8516 ± 0.0180` | `0.9099 ± 0.0177` | `0.6597 ± 0.0527` | `0.5404 ± 0.0122` | `0.5935 ± 0.0256` | `0.5454 ± 0.0639` |
| **`A4_PM`** | `GraphSAGE Forward-Only Param-Matched` (`h=174`) | **Huấn luyện mới** | `227.681` | `0.8556 ± 0.0173` | `0.9137 ± 0.0119` | `0.7127 ± 0.0427` | `0.5452 ± 0.0262` | `0.6164 ± 0.0066` | `0.6157 ± 0.0198` |
| **`A5`** | `BiDir-GraphSAGE Improved` (`h=128, NoRes`) | **Tái sử dụng** | `227.778` | **`0.9065 ± 0.0033`** | **`0.9470 ± 0.0123`** | `0.6220 ± 0.0392` | `0.5247 ± 0.0082` | `0.5687 ± 0.0176` | `0.5048 ± 0.0704` |
| **`A5_NoEdge`** | `BiDir-SAGE Inference 0-Edge Perturbation` | **Nhiễu suy luận mới** | `227.778` *(frozen)* | `0.6880 ± 0.0331` | `0.7778 ± 0.0405` | `0.5843 ± 0.0495` | `0.4388 ± 0.0182` | `0.5002 ± 0.0210` | `0.5220 ± 0.0180` |
| **`A6`** | `Fusion: RF + XGBoost` | **Tái sử dụng** | — | `0.9794 ± 0.0008` | `0.9934 ± 0.0003` | `0.8767 ± 0.0230` | `0.7252 ± 0.0015` | `0.7937 ± 0.0087` | `0.7928 ± 0.0012` |
| **`A7`** | `Fusion: RF + BiDir-GraphSAGE` *(Comparison)* | **Tái sử dụng** | `227.778` | `0.9807 ± 0.0006` | `0.9922 ± 0.0007` | **`0.9721 ± 0.0110`** | `0.7145 ± 0.0098` | **`0.8235 ± 0.0038`** | `0.7919 ± 0.0023` |
| **`A8`** | `Fusion: XGBoost + BiDir-GraphSAGE` | **Tính mới (Val)** | `227.778` | `0.9815 ± 0.0011` | `0.9927 ± 0.0009` | `0.8941 ± 0.0291` | `0.7248 ± 0.0041` | `0.8004 ± 0.0091` | `0.7941 ± 0.0035` |
| **`A9` ★** | **`Tri-Fusion: RF + XGB + BiDir-SAGE` *(Official)*** | **Tái sử dụng** | `227.778` | **`0.9848 ± 0.0006`** | **`0.9935 ± 0.0006`** | `0.9290 ± 0.0278` | **`0.7261 ± 0.0042`** | **`0.8149 ± 0.0092`** | `0.7938 ± 0.0020` |

*(Lý do phải huấn luyện mới `A4` thay vì lấy dòng `SAGE_NoTS_Clip_Dir_CE25` cũ trong Stage 3: dòng cũ trong `stage3_gnn_validation_ablation.csv` chỉ chạy 1 seed=42 và bật `use_residual=True`, trong khi `A5` `SAGE_Improved` thực tế dùng `use_residual=False`. Việc huấn luyện mới `A4` và `A4_PM` với `use_residual=False` qua đủ 5 seeds giúp đồng bộ cấu hình bỏ nhánh skip ngoài và kiểm soát quy mô tham số khả học (`~227.5k–227.8k`); tuy nhiên, cân bằng số lượng tham số chỉ kiểm soát dung lượng tham số chứ không loại bỏ hoàn toàn khác biệt cảm nạp kiến trúc giữa phép chiếu độc lập từng nút, tổng hợp láng giềng 1 chiều và tổng hợp 2 nhánh tách trọng số.)*

---

## 3. Phân Tích Chuyên Sâu Controlled Graph Ablation (`A3` vs `A4` vs `A5` & `A5_NoEdge`)

1. **Sự khác biệt giữa `No-Message-Passing` (`A3` / `A3_PM`) và `Forward-Only` (`A4` / `A4_PM`)**:
   - `A3` (`EgoOnlySAGEControl`) loại bỏ hoàn toàn nhánh tổng hợp láng giềng `W_rel * mean_{j in N(i)} h_j` trong cả lúc huấn luyện lẫn suy luận, giữ nguyên cấu trúc 2 khối chiếu tuyến tính + `LayerNorm` + `GELU` + `Dropout(0.35)` trên `165` đặc trưng `NoTS`.
   - Khi chuyển từ `A3` sang `A4` (`Forward-only`), **xếp hạng xác suất (`PR-AUC`) tăng rõ rệt** trên cả Validation (`0.8857 ± 0.0112` $\rightarrow$ `0.9099 ± 0.0177`, `+0.0242 ± 0.0158`; bản khớp tham số `0.8803 ± 0.0150` $\rightarrow$ `0.9137 ± 0.0119`, **`+0.0334 ± 0.0088`**) và Historical Test (`A3_PM 0.5629 ± 0.0380` $\rightarrow$ `A4_PM 0.6157 ± 0.0198`, **`+0.0528 ± 0.0204`**), đồng thời Recall trên Historical Test tăng trung bình `+2.03%` (`A3_PM -> A4_PM`) đến `+2.27%` (`A3 -> A4`; trên Validation tăng nhẹ `+0.55%` đến `+0.63%`).
   - Tuy nhiên, điểm `Val F1` tại ngưỡng rời rạc của `A4` (`0.8516`) không vượt `A3` (`0.8596`) vì `A4` bị sụt giảm nặng trên `861` nút Validation không có cạnh đi vào (`in_degree == 0`: `Val F1 = 0.7972` so với `0.8775` của `A3`), trong khi chỉ cải thiện trên các nút có `in_degree >= 1` (`0.8684` vs `0.8534`).
2. **Sự khác biệt giữa `Forward-Only` (`A4` / `A4_PM`) và `BiDir-GraphSAGE` (`A5`)**:
   - Ngay cả khi đã cân bằng số lượng tham số sát tới `0.04%` (`A4_PM`: `227.681` tham số vs `A5`: `227.778` tham số), `A5` vẫn vượt `A4_PM` **`+0.0510 ± 0.0169` điểm F1 trên Validation (`0.8556` $\rightarrow$ `0.9065`, thắng 5/5 seeds)** và tăng `Val PR-AUC` từ `0.9137` lên **`0.9470` (`+0.0333`)**.
   - Bảng phân tầng bậc đồ thị ([node_degree_analysis.csv](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/node_degree_analysis.csv)) chỉ rõ cơ chế: trên `861` nút Validation có `in_degree == 0`, cạnh truyền tin ngược `conv_rev` giúp `Val F1` nhảy từ **`0.7972` lên `0.9301` (`+0.1329`)**, giải cứu hoàn toàn điểm mù cấu trúc một chiều mà không cần giả định giao dịch Bitcoin đi ngược chiều thật.
3. **Phân biệt rõ `Retrained Ego-Only` (`A3`) và `Inference-Time Edge Removal` (`A5_NoEdge`)**:
   - Khi rút toàn bộ cạnh ở thời điểm suy luận trên checkpoint `A5` đã huấn luyện (`A5_NoEdge`), `Validation F1` sụt thảm hại **`-0.2186` điểm (`0.9065` $\rightarrow$ `0.6880`)** và Recall mất `-29.1%` (`148` giao dịch Illicit bị bỏ sót thêm trên Validation). Điều này chứng minh `A5` thực sự khai thác mạnh thông tin cấu trúc cạnh chứ không chỉ học ghi nhớ đặc trưng nút. Ngược lại, khi huấn luyện lại kiến trúc không cạnh từ đầu (`A3`), mạng tự thích nghi trọng số với `165` đặc trưng `AF` để đạt `Val F1 = 0.8596`. Hai thí nghiệm trả lời hai câu hỏi hoàn toàn khác nhau và được tách biệt minh bạch.

---

## 4. Phân Tích Fusion Ablation: Hai Phương Pháp Đối Chứng Độc Lập (Mục 9)

Bảng tổng hợp chênh lệch ghép cặp qua 5 seeds ([paired_metric_deltas.csv](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/paired_metric_deltas.csv) & [fusion_ablation_summary.csv](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/fusion_ablation_summary.csv)):

| So sánh đối chứng | Phương pháp | $\Delta\text{Val F1}$ (`Mean ± SD`) | $\Delta\text{Test F1}$ (`Mean ± SD`) | $\Delta\text{Test Prec}$ | $\Delta\text{Test FP}$ | $\Delta\text{Test FN}$ | Số seeds thắng (Val / Test) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A1 (RF)` $\rightarrow$ `A7 (RF + SAGE)`** | **PP 2**: Chọn lại `α, p*` trên Val | **`+0.0064 ± 0.0012`** | **`+0.0362 ± 0.0196`** | **`+0.1123`** | **`-108.6`** | `+13.8` | **`5/5` / `5/5`** |
| **`A2 (XGB)` $\rightarrow$ `A8 (XGB + SAGE)`** | **PP 2**: Chọn lại `α, p*` trên Val | **`+0.0082 ± 0.0018`** | **`+0.0274 ± 0.0077`** | **`+0.0696`** | **`-74.2`** | `+3.0` | **`5/5` / `5/5`** |
| **`A6 (RF+XGB)` $\rightarrow$ `A9 (Tri-Fusion)`** | **PP 2**: Chọn độc lập trên Val | **`+0.0053 ± 0.0009`** | **`+0.0213 ± 0.0134`** | **`+0.0523`** | **`-50.2`** | `-1.0` | **`5/5` / `4/5`** |
| **`A9_DropSAGE` $\rightarrow$ `A9 (Tri-Fusion)`** | **PP 1**: Chuẩn hóa lại trọng số từ `A9` | **`+0.0061 ± 0.0008`** | **`+0.0233 ± 0.0178`** | **`+0.0576`** | **`-57.2`** | `-0.2` | **`5/5` / `4/5`** |
| **`A9_DropXGB` $\rightarrow$ `A9 (Tri-Fusion)`** | **PP 1**: Chuẩn hóa lại trọng số từ `A9` | **`+0.0140 ± 0.0135`** | `+0.0341 ± 0.0700` | `-0.0002` | `+4.0` | `-57.0` | **`5/5` / `4/5`** |
| **`A9_DropRF` $\rightarrow$ `A9 (Tri-Fusion)`** | **PP 1**: Chuẩn hóa lại trọng số từ `A9` | **`+0.0069 ± 0.0040`** | `+0.0054 ± 0.0042` | `+0.0076` | `-7.2` | `-4.0` | **`5/5` / `4/5`** |

> **Nhận xét quan trọng**: Cả hai phương pháp — **Phương pháp 1 (loại bỏ thành phần `SAGE` khỏi `Tri-Fusion` rồi chuẩn hóa lại `w_rf + w_xgb = 1`)** và **Phương pháp 2 (tối ưu độc lập `RF + XGB` trên Validation)** — đều cho kết quả đồng nhất tuyệt đối: việc đưa `BiDir-GraphSAGE` vào hệ thống cây nâng `Val F1` thêm `+0.0053` đến `+0.0082` trên **cả 5/5 seeds** và nâng `Historical Test F1` thêm **`+0.0213` đến `+0.0362`** nhờ triệt tiêu hàng chục đến hàng trăm ca báo động giả (`FP`).

---

## 5. Phân Tích Lỗi Mức Nút: Bao Nhiêu Lỗi Được Sửa vs Bao Nhiêu Lỗi Mới Phát Sinh? (Mục 11)

Báo cáo đầy đủ cả chiều tích cực và chiều tiêu cực của GNN (trung bình ± SD qua 5 seeds từ [error_correction_summary.csv](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/error_correction_summary.csv)):

| Cặp so sánh | Tập dữ liệu | Cùng đúng | Cùng sai | **Tổng lỗi GNN sửa được** (`FP sửa` + `FN sửa`) | **Tổng lỗi mới do GNN gây ra** (`FP mới` + `FN mới`) | **Giảm lỗi ròng (`Net Gain`)** | Tỷ lệ Sửa / Hại |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RF (A1)` $\rightarrow$ `RF + SAGE (A7)`** | **Validation (`2.989`)** | `2958.2` | `14.6` | **`11.4 ± 0.5`** (`7.8 FP` + `3.6 FN`) | **`4.8 ± 1.3`** (`0.8 FP` + `4.0 FN`) | **`+6.6 ± 1.1`** (`5/5` dương) | **`2.53x`** |
| **`RF (A1)` $\rightarrow$ `RF + SAGE (A7)`** | **Hist. Test (`16.670`)** | `16216.0` | `304.0` | **`122.4 ± 45.4`** (`117.0 FP` + `5.4 FN`) | **`27.6 ± 7.1`** (`8.4 FP` + `19.2 FN`) | **`+94.8 ± 48.2`** (`5/5` dương) | **`4.76x`** |
| **`RF+XGB (A6)` $\rightarrow$ `Tri-Fusion (A9)`** | **Validation (`2.989`)** | `2966.0` | `13.2` | **`7.6 ± 1.9`** (`3.4 FP` + `4.2 FN`) | **`2.2 ± 1.1`** (`0.2 FP` + `2.0 FN`) | **`+5.4 ± 0.9`** (`5/5` dương) | **`3.85x`** |
| **`RF+XGB (A6)` $\rightarrow$ `Tri-Fusion (A9)`** | **Hist. Test (`16.670`)** | `16250.4` | `346.4` | **`62.2 ± 32.4`** (`58.0 FP` + `4.2 FN`) | **`11.0 ± 3.5`** (`7.8 FP` + `3.2 FN`) | **`+51.2 ± 34.1`** (`4/5` dương*) | **`6.72x`** |
| **`XGB (A2)` $\rightarrow$ `XGB + SAGE (A8)`** | **Validation (`2.989`)** | `2959.0` | `16.0` | **`11.2 ± 1.5`** (`6.2 FP` + `5.0 FN`) | **`2.8 ± 1.1`** (`1.0 FP` + `1.8 FN`) | **`+8.4 ± 1.7`** (`5/5` dương) | **`5.00x`** |
| **`XGB (A2)` $\rightarrow$ `XGB + SAGE (A8)`** | **Hist. Test (`16.670`)** | `16195.6` | `380.4` | **`82.6 ± 19.5`** (`80.2 FP` + `2.4 FN`) | **`11.4 ± 1.5`** (`6.0 FP` + `5.4 FN`) | **`+71.2 ± 20.4`** (`5/5` dương) | **`7.43x`** |

*(\*Ghi chú trung thực: Ở cặp `RF+XGB -> Tri-Fusion` trên Historical Test, 4 seeds `100, 777, 999, 2024` giảm ròng lần lượt `+55, +54, +70, +83` lỗi, trong khi riêng `Seed 42` sửa được `7` lỗi [`1 FP + 6 FN`] nhưng phát sinh `13` lỗi `FP` mới [lỗ ròng `-6` nút trên `16.670` nút, làm Test F1 của riêng Seed 42 thấp hơn `A6` `0.0012`]. Báo cáo giữ nguyên không chỉnh sửa để phản ánh đúng phương sai chọn ngưỡng trên Validation).*

### Phân Tích Điều Kiện Đồ Thị Nơi GNN Phát Huy Tác Dụng vs Gây Hại (`node_degree_analysis.csv`)
- **Nơi GNN giúp ích mạnh nhất**:
  1. **Các giao dịch hợp pháp (`GroundTruth_Licit`) bị mô hình cây nghi ngờ nhầm**: Trên Test, `RF + SAGE` khử trung bình **`117.0` ca báo động giả** chỉ đổi lấy `8.4` ca báo động giả mới (lợi ích ròng `+108.6` nút); `Tri-Fusion` khử **`58.0` ca báo động giả** đổi lấy `7.8` ca mới (`+50.2` nút).
  2. **Các nút có cạnh đi ra (`out_degree = 1..5`) và đặc biệt nhóm `in_degree == 0`**: Trên `5.816` nút Test không có cạnh đi vào (`in_degree == 0`), `RF + SAGE` sửa `49.0` lỗi và chỉ gây `5.2` lỗi mới (`Net +43.8` nút; `F1` tăng từ `0.4702` lên `0.5135`); `Tri-Fusion` sửa `21.6` lỗi so với `3.8` lỗi mới (`Net +17.8` nút).
- **Nơi GNN gây bất lợi nhẹ (Trade-off cần lưu ý)**:
  - Trên lớp `Illicit` của Historical Test (`A1 -> A7`), việc yêu cầu thêm sự đồng thuận từ `BiDir-GraphSAGE` cứu được `5.4` ca `FN` nhưng làm rớt nhẹ `19.2` ca `TP` cận biên thành `FN` (khi giao dịch bất hợp pháp đứng lẻ loi giữa cụm láng giềng hợp pháp/chưa gán nhãn, làm Recall giảm nhẹ `-1.27%` từ `0.7272` xuống `0.7145`, nhưng bù lại Precision tăng vọt `+11.23%` từ `0.8598` lên `0.9721`). Trong khi đó `Tri-Fusion` (`A9`) cân bằng tốt hơn cả hai chiều trên lớp `Illicit` (`4.2 FN` được cứu vs `3.2 FN` phát sinh, giữ nguyên `Recall = 0.7261`).

---

## 6. Năm Nghiên Cứu Tình Huống Thực Tế Trên Tập Validation (`case_studies.csv`, Seed 42)

Toàn bộ 7 bản ghi đại diện cho 5 nhóm tình huống đều được trích xuất tự động bằng quy tắc tất định trên **Validation (`Steps 31–34`)**, không dùng SHAP/GNNExplainer giả lập (xem đầy đủ tại [case_studies.csv](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/case_studies.csv)):

1. **Case 1 — Mô hình cây sai, Fusion có GNN sửa đúng (`Validation`)**:
   - `Case_1A_Val` (`A1 vs A7`): `txId = 355213280` (`node_index = 130109`, `step = 32`, nhãn thật **`Illicit = 1`**, `in_deg = 0, out_deg = 1`, nối trực tiếp tới `1` nút Illicit). `RF` cho điểm thấp `P_RF = 0.2675 < 0.36` (bỏ lọt tội phạm `FN`), nhưng `BiDir-GraphSAGE` thu tín hiệu ngược từ nút con Illicit đạt **`P_SAGE_BiDir = 0.9992`** kéo `P_Fusion = 0.4504 >= 0.44` $\rightarrow$ **phát hiện đúng Illicit**.
   - `Case_1B_Val_Official` (`A6 vs A9`): `txId = 355163044` (`node_index = 130515`, `step = 32`, nhãn thật **`Illicit = 1`**). `RF+XGB` dự đoán `0.3332 < 0.52` (sai `FN`), `P_SAGE_BiDir = 0.9960` kéo `Tri-Fusion` lên `0.4625 >= 0.42` $\rightarrow$ **sửa đúng Illicit**.
2. **Case 2 — Mô hình cây đúng, Fusion có GNN làm sai (`Validation` — Báo cáo trung thực lỗi phát sinh)**:
   - `Case_2A_Val` (`A1 vs A7`): `txId = 355124096` (`node_index = 130032`, `step = 32`, nhãn thật **`Licit = 0`**, nối với 1 nút `unknown`). `RF` đúng (`P_RF = 0.2675 < 0.36`), nhưng cả 3 biến thể GNN đều nghi ngờ mạnh (`P_SAGE_BiDir = 0.9972`) kéo `P_Fusion = 0.4499 >= 0.44` $\rightarrow$ **gây 1 báo động giả `FP` cận ngưỡng**.
   - `Case_2B_Val_Official` (`A6 vs A9`): `txId = 91835792` (`node_index = 131374`, `step = 33`, nhãn thật **`Licit = 0`**, cụm 2-hop gồm `20` nút). `RF+XGB` đạt `0.3851 < 0.52` (đúng), `P_SAGE_BiDir = 0.7260` kéo `Tri-Fusion` lên `0.4565 >= 0.42` $\rightarrow$ **duy nhất `1` ca lỗi phát sinh của `Tri-Fusion` trên toàn bộ Validation Seed 42**.
3. **Case 3 — Đồng thuận tuyệt đối giữa RF và GNN (`Validation`)**:
   - `txId = 355124094` (`node_index = 126966`, `step = 32`, nhãn thật **`Illicit = 1`**, cụm 2-hop `58` nút): `P_RF = 1.0000`, `P_XGB = 0.9995`, `P_SAGE_BiDir = 0.9996`, `P_TriFusion = 0.9997`.
4. **Case 4 — Bất đồng cực đại giữa RF và GNN (`Validation`)**:
   - `txId = 274527125` (`node_index = 128754`, `step = 32`, nhãn thật **`Illicit = 1`**, `in_deg = 1` từ 1 nút `unknown`): Đặc trưng cục bộ rõ nét nên `P_RF = 0.9975`, trong khi láng giềng `unknown` có đặc trưng giống hợp pháp khiến `P_SAGE_BiDir = 0.0011`. Nhờ trọng số pha trộn hợp lý (`0.75 RF + 0.25 SAGE`), `P_Fusion = 0.7484 >= 0.44` **vẫn giữ được quyết định đúng của RF**!
5. **Case 5 — Nút không có cạnh đi vào (`in_degree == 0`) được `BiDir-GraphSAGE` cứu (`Validation`)**:
   - `txId = 355098236` (`node_index = 129464`, `step = 32`, nhãn thật **`Illicit = 1`**, `in_deg = 0, out_deg = 1`, cụm 2-hop rộng `143` nút): Mô hình `Forward-only` (`A4`) bị mù thông tin đầu vào nên dự đoán sai thảm hại **`P_SAGE_Fwd = 0.0303`**, trong khi `BiDir-GraphSAGE` (`A5`) truyền tin ngược từ nhánh con 143 nút đạt **`P_SAGE_BiDir = 0.9985`** (1 trong `40` nút `in_degree = 0` trên Validation được `BiDir` sửa lỗi trực tiếp so với `Forward-only`).

---

## 7. Danh Mục Biểu Đồ & Tệp Đầu Ra (`results/final_ablation/`)

- **Biểu đồ thực nghiệm (`results/final_ablation/figures/`)**:
  1. [fig1_f1_all_configurations.png](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/figures/fig1_f1_all_configurations.png) — So sánh Validation & Historical Test Illicit F1 (`A1–A9`).
  2. [fig2_precision_recall_comparison.png](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/figures/fig2_precision_recall_comparison.png) — Không gian đánh đổi Precision – Recall của `A1–A9`.
  3. [fig3_controlled_graph_ablation.png](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/figures/fig3_controlled_graph_ablation.png) — Đối chứng có kiểm soát `No-MP` vs `Forward-only` vs `BiDir` (kèm bản khớp tham số & nhiễu xóa cạnh lúc suy luận).
  4. [fig4_fusion_with_vs_without_gnn.png](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/figures/fig4_fusion_with_vs_without_gnn.png) — Đối chứng trực tiếp các cặp Fusion không có GNN vs có `BiDir-GraphSAGE`.
  5. [fig5_errors_corrected_vs_introduced.png](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/figures/fig5_errors_corrected_vs_introduced.png) — Số lượng lỗi `FP/FN` được sửa so với lỗi mới phát sinh trên Validation & Test.
- **Bảng dữ liệu CSV & Manifest**:
  - [ablation_config_manifest.json](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/ablation_config_manifest.json), [ablation_all_seeds.csv](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/ablation_all_seeds.csv), [ablation_summary.csv](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/ablation_summary.csv), [graph_ablation_summary.csv](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/graph_ablation_summary.csv), [fusion_ablation_summary.csv](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/fusion_ablation_summary.csv), [paired_metric_deltas.csv](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/paired_metric_deltas.csv), [error_correction_summary.csv](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/error_correction_summary.csv), [node_degree_analysis.csv](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/node_degree_analysis.csv), [case_studies.csv](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/case_studies.csv).

---

## 8. Giới Hạn Phương Pháp Luận & Mức Độ Sẵn Sàng Cho Giai Đoạn XAI / Web Demo

1. **Giới hạn thống kê, nhân quả & giao thức đánh giá**:
   - **Quy tắc chọn mô hình & `test-set reuse`**: `12_TriFusion_RF_XGB_SAGE` (`A9`) giữ vai trò mô hình chính thức được chọn bằng Validation (`Val F1 = 0.9848 ± 0.0006`, `Test F1 = 0.8149 ± 0.0092`); `08_Fusion_RF_GraphSAGE_Improved` (`A7`) được báo cáo là mô hình có `Historical Test F1` quan sát cao nhất (`0.8235 ± 0.0038`). Tập `steps 35–49` đã từng được quan sát ở các giai đoạn trước của dự án nên `test-set reuse` vẫn là giới hạn nghiên cứu cố hữu.
   - **Snapshot-transductive không đồng nghĩa với dự đoán thời gian thực tiền chi tiêu (`strictly real-time prediction`)**: Đồ thị hoàn toàn không có cạnh xuyên bước thời gian (`0` rò rỉ tương lai `> t`), nhưng trong phạm vi mỗi cửa sổ rời rạc `t` (2 tuần), nhánh `conv_rev` truyền thông tin từ giao dịch con cùng bước `t` — phù hợp cho phân tích điều tra theo lô snapshot hơn là chấm điểm mempool trước khi UTXO được chi tiêu.
   - **Tương quan thực nghiệm và kiểm soát tham số**: Các phân tích theo bậc nút, độ trôi phân phối (`step >= 43`) và đối chứng khớp tham số (`A3_PM`, `A4_PM`) cung cấp bằng chứng cơ chế thực nghiệm có kiểm soát dung lượng tham số, nhưng không đồng nghĩa với chứng minh nhân quả tuyệt đối từ dữ liệu quan sát và không loại bỏ mọi khác biệt cảm nạp kiến trúc giữa các họ mô hình.
2. **Sẵn sàng triển khai XAI & Web Demo**: Cả hai gói mô hình trong `results/final_model/bundles/` (`tri_fusion` và `rf_bidir_sage`) đều đã đóng gói đầy đủ `StandardScaler`, `RF_Tuned`, `XGB_Tuned`, `SAGE_Improved`, bảng ánh xạ `node_index <-> txId`, trọng số kết hợp và ngưỡng phân loại chuẩn xác từng seed, hoàn toàn sẵn sàng để tính TreeSHAP + GNNExplainer hai chiều và tích hợp lên giao diện Web ở giai đoạn kế tiếp.
