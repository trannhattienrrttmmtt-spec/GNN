# Báo Cáo Kiểm Chứng Cuối Cùng Nghiên Cứu Elliptic (`final_verification_report.md`)

- **Thời điểm kiểm chứng (UTC)**: `2026-12-04T07:56:15.437090+00:00`
- **Trạng thái tổng thể Phase A**: **`VERIFIED — KHÔNG CÓ BLOCKER VỀ TOÀN VẸN MÔ HÌNH (SẴN SÀNG CHUYỂN SANG PHASE B)`**
- **Mô hình chính thức (`Official Validation-Selected Model`)**: **`12_TriFusion_RF_XGB_SAGE`** (`final-tri_fusion-5seeds-8c6b4a519c6a`) — `Val F1 = 0.9848 ± 0.0006`, `Historical Test F1 = 0.8149 ± 0.0092`.
- **Mô hình đối sánh (`Highest Observed Test F1`)**: **`08_Fusion_RF_GraphSAGE_Improved`** (`final-rf_bidir_sage-5seeds-161bc1e2349f`) — `Val F1 = 0.9807 ± 0.0006` (#6/16), `Historical Test F1 = 0.8235 ± 0.0038`.
- **Bảo toàn gói XAI Tuần 5/6**: `week5-xai-af-seed42-26c2e41d0968` (`SHA256 = 0e029caff7478171...`, `48` tệp Week 5 & `917` tệp Week 6 giữ nguyên tuyệt đối).

---

## 1. Kết Quả Đối Chiếu Số Liệu Độc Lập Từ Kết Quả Từng Seed (`A1`, `ddof=1`)

Toàn bộ xác suất từng seed (`42, 100, 777, 999, 2024`) đã được nạp lại độc lập từ `.npz` và tính lại ma trận nhầm lẫn, `Illicit F1`, `Precision`, `Recall`, `PR-AUC` với độ lệch chuẩn mẫu `ddof=1`:

- **Tệp CSV nguồn (`ablation_all_seeds.csv`, `ablation_summary.csv`, `graph_ablation_summary.csv`, `fusion_ablation_summary.csv`, `paired_metric_deltas.csv`, `error_correction_summary.csv`, `node_degree_analysis.csv`, `case_studies.csv`)**: **Khớp `100%` (sai số `< 1e-12`)** so với kết quả tính lại trực tiếp từ từng seed.
- **Tổng số giao dịch có nhãn trong từng bảng**: `Train (1–30) = 26.905` (`2.954` Illicit, `23.951` Licit), `Validation (31–34) = 2.989` (`508` Illicit, `2.481` Licit), `Historical Test (35–49) = 16.670` (`1.083` Illicit, `15.587` Licit). Mọi phân hoạch trong `error_correction_summary.csv` (`Both_Correct + Both_Wrong + Corrected + Introduced`) và `node_degree_analysis.csv` đều cộng đúng `2.989` và `16.670` nút.
- **7 bản ghi Case Studies (`case_studies.csv`, Seed 42)**: Phép tính tổ hợp tuyến tính xác suất (`Fusion arithmetic`) khớp tuyệt đối (`sai số < 2e-6` do làm tròn 6 chữ số thập phân trong CSV).

### Các Sai Lệch Ghi Chép Trong `final_ablation_report.md` Đã Phát Hiện & Tự Động Sửa Triệt Để

| Hạng mục kiểm tra | Giá trị cũ trong Markdown | Giá trị chuẩn từ Per-Seed (`ddof=1`) | Nguyên nhân & Cách khắc phục |
| :--- | :---: | :---: | :--- |
| **`A3 Validation PR-AUC`** | `0.8891` | **`0.8857 ± 0.0112`** (`0.885734`) | Lỗi chép tay vào Markdown; đã sinh tự động lại từ `ablation_summary.csv`. |
| **`A4 Validation PR-AUC`** | `0.9133` | **`0.9099 ± 0.0177`** (`0.909930`) | Lỗi chép tay (`Δ = +0.0242` vốn đã đúng, 2 đầu mút bị lệch `+0.0034`); đã sửa cả Bảng Mục 2 và Mục 3. |
| **`A8 Test Precision Std`** | `± 0.0163` | **`± 0.0291`** (`0.029079`) | Lỗi chép tay độ lệch chuẩn của `A8`; đã sinh tự động lại toàn bảng. |
| **`A8 Test Recall & PR-AUC Std`** | `± 0.0035` / `± 0.0020` | **`± 0.0041` / `± 0.0035`** | Đã cập nhật chính xác từ `ddof=1` qua 5 seeds. |
| **`A3, A3_PM, A4, A4_PM, A5_NoEdge Test Stds`** | Các cột `± SD` chép tay lệch nhẹ | **Đã tái sinh tự động 100% ô bảng Mục 2** | Bảng Mục 2 trong `final_ablation_report.md` nay được render tự động bằng code từ nguồn đã kiểm chứng. |
| **Số `FP` trung bình của `A3`/`A4` ở Mục 1 (dòng 27)** | `287–310 FP` | **`268.4` FP (`A3`) & `305.8` FP (`A4`)** (`183.4` `A3_PM`, `242.4` `A4_PM`) | Thay khoảng ước lượng bằng trung bình 5 seeds chính xác. |
| **Diễn đạt khoa học ở Mục 2 (dòng 49) & Mục 8** | *"loại bỏ hoàn toàn biến nhiễu kiến trúc..."* | **Đính chính chuẩn mực theo Mục A3** | Làm rõ khớp số tham số chỉ kiểm soát dung lượng mô hình, không loại bỏ mọi khác biệt cảm nạp kiến trúc; không suy diễn nhân quả từ tương quan. |

---

## 2. Kiểm Chứng Toàn Vẹn Model Bundles & Tương Đương Dự Đoán (`A2`)

Đã nạp lại từ đĩa đủ **5/5 seeds (`42, 100, 777, 999, 2024`)** cho cả hai gói `final-tri_fusion-5seeds-8c6b4a519c6a` và `final-rf_bidir_sage-5seeds-161bc1e2349f`:

- **Kiểm tra SHA256**: `55/55` tệp nhị phân & manifest trong `manifests/final_artifact_checksums.csv` khớp 100% mã băm SHA256 và dung lượng byte.
- **Tiền xử lý & Đặc trưng**: `StandardScaler` khớp đúng `165` đặc trưng `NoTS` theo thứ tự `f_0 .. f_164` (bỏ cột 0 `time_step`, fit riêng trên `26.905` nút có nhãn `steps 1–30`); biến đổi ngoại lai cho GNN `5.0 * arcsinh(z / 5.0)` không tham số; ánh xạ nhãn `1 -> 1 (Illicit)`, `2 -> 0 (Licit)`, `unknown -> -1`.
- **Cấu hình GNN thực tế**: Toàn bộ 5 checkpoint `SAGE_Improved_seed*.pt` xác nhận `bidirectional=True`, **`use_residual=False`**, `hidden=128`, `dropout=0.35`, `227.778` tham số.
- **Sai số xác suất cực đại khi chạy lại suy luận (`Reloaded Model vs Saved .npz`)**:
  - `RF_Tuned` (`Val` / `Test`): **`0.00e+00` / `0.00e+00`**
  - `XGB_Tuned` (`Val` / `Test`): **`0.00e+00` / `0.00e+00`**
  - `BiDir-GraphSAGE` prefix forward pass (`Val <= 34` / `Test 35..49` step-by-step): **`1.79e-07` / `2.38e-07`**
  - `Tri-Fusion` (`Val` / `Test`): **`5.36e-08` / `6.25e-08`** (`0` nhãn dự đoán thay đổi trên toàn bộ `2.989` nút Val & `16.670` nút Test qua cả 5 seeds)
  - `RF + BiDir-GraphSAGE` (`Val` / `Test`): **`3.87e-08` / `5.96e-08`** (`0` nhãn dự đoán thay đổi)

---

## 3. Kiểm Thử Hồi Quy (`A4`) & Giới Hạn Khoa Học (`A3`)

- **Tổng số bài kiểm thử tự động (`unittest discover -s tests -p "test_*.py"`)**: **`91/91 PASS` (`0 FAIL`, `0 ERROR`)** trên `18` module kiểm thử (`240.38s`).
- **Các giới hạn khoa học được giữ nguyên minh bạch**:
  1. `Tri-Fusion` là mô hình chính thức được chọn bằng Validation; `RF + BiDir-GraphSAGE` là mô hình có `Historical Test F1` quan sát cao nhất.
  2. GNN bổ trợ hiệu quả cho mô hình cây khi kết hợp xác suất (giảm mạnh `FP`), nhưng GNN độc lập chưa tổng quát hóa tốt dưới dịch chuyển phân phối dài hạn (`steps 35–49`, đặc biệt sau `step 43`).
  3. `Test-set reuse` trên `steps 35–49` vẫn là giới hạn đánh giá lịch sử của bộ dữ liệu Elliptic.
  4. Giao thức đồ thị `snapshot-transductive` trong từng bước 2 tuần không đồng nghĩa với dự đoán thời gian thực tiền chi tiêu trên mempool (`strictly real-time prediction`).
  5. Không suy diễn nhân quả từ tương quan quan sát và không tuyên bố cân bằng số lượng tham số loại bỏ mọi biến nhiễu kiến trúc.
- **Mức độ sẵn sàng cho XAI**: Cả hai gói mô hình đóng băng đã lưu đầy đủ mô hình thành phần, bộ chuẩn hóa, ánh xạ `node_index <-> txId`, trọng số kết hợp và ngưỡng theo từng seed, sẵn sàng 100% cho XAI thế hệ mới mà không ảnh hưởng tới `week5-xai-af-seed42-26c2e41d0968`.
