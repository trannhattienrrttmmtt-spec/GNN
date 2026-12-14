# PHASE 7 — LIVE ALERT DISTRIBUTION ANALYSIS REPORT

## 1. Bối cảnh phân tích
- Phiên smoke test nhỏ ban đầu từng ghi nhận **13/30 (43,33%)** cảnh báo, cao hơn mức tham chiếu Validation P95 (5%).
- Báo cáo này phân tích nguyên nhân thực tế trên toàn bộ dữ liệu thực tế trong SQLite Monitoring DB mà **không hiệu chuẩn lại threshold** và **không coi tỷ lệ cảnh báo là False Positive Rate** (vì dữ liệu Mainnet không có nhãn ground truth AML).

## 2. Tỷ lệ cảnh báo theo từng Cohort thực tế

| Cohort | Số giao dịch (`n`) | Cảnh báo (`>=P95`) | Tỷ lệ `>=P95` (%) | Mức cao (`>=P99`) | Tỷ lệ `>=P99` (%) | Median Score | Mean Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `overall_scored` | 1,430 | 96 | 6.71% | 34 | 2.38% | 0.0061 | 0.0497 |
| `historical_backlog_blocks_le_979024` | 21 | 7 | 33.33% | 2 | 9.52% | 0.0528 | 0.1281 |
| `newly_collected_confirmed_gt_979024` | 1,409 | 89 | 6.32% | 32 | 2.27% | 0.0060 | 0.0486 |
| `full_context_parents_ge_1` | 672 | 19 | 2.83% | 9 | 1.34% | 0.0009 | 0.0255 |
| `limited_context_parents_eq_0` | 758 | 77 | 10.16% | 25 | 3.30% | 0.0220 | 0.0712 |
| `unbiased_fresh_block_#979238` | 10 | 5 | 50.00% | 3 | 30.00% | 0.1478 | — |

## 3. Chẩn đoán nguyên nhân thực tế
1. **Hiệu ứng kích thước mẫu nhỏ & chọn lọc ban đầu**: Khi mẫu chỉ có `n=30` (1 trang block đơn lẻ trong smoke test trước), tỷ lệ cảnh báo dao động mạnh (`43,33%`). Khi quy mô tăng lên hàng trăm giao dịch confirmed liên tục (`n=1430`), tỷ lệ cảnh báo giảm mạnh về **6.71%**.
2. **Chênh lệch độ phủ ngữ cảnh đồ thị (Context Coverage / Training-Serving Skew)**: Tập huấn luyện v3.0 (63.832 giao dịch trong nhiều ngày liên tiếp) có tỷ lệ cha 1-hop `full` cao hơn so với các block đơn lẻ mới thu thập trong phiên giám sát ngắn (đa số cha 1-hop ở trạng thái `stub_reference` nếu giao dịch cha nằm ở các block cũ hơn trước khi mở monitoring). So sánh trực tiếp cohort `full_context_parents_ge_1` vs `limited_context_parents_eq_0` ở bảng trên cho thấy rõ tác động này.
3. **Biến động phân phối phí & cấu trúc giao dịch Mainnet (Feature Distribution Shift)**: Phí mạng (fee rate), tỷ lệ Taproot/SegWit và kích thước batch thanh toán thay đổi theo từng thời điểm trong ngày so với cửa sổ Validation v3.0 cố định.
4. **Không trùng lặp prediction / Không lệch model version**: `0` duplicate predictions, `100%` sử dụng đúng bundle `bitcoin-mainnet-utxo-gad-v3.0-multiday` và ngưỡng đóng băng (`P95`, `P99`, `P99.5`).

## 4. Kết luận
- Giữ nguyên ngưỡng hiệu chuẩn đóng băng từ tập Validation v3.0 (không ép tỷ lệ cảnh báo về 5%).
- Tỷ lệ cảnh báo phản ánh độ hiếm kỹ thuật/cấu trúc tương đối so với phân phối Validation v3.0, **không phải xác suất rửa tiền (AML probability)**.