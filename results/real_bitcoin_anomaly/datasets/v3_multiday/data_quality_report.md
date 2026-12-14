# Báo Cáo Chất Lượng Dữ Liệu Bitcoin Mainnet (`data_quality_report.md`)

- **Phiên bản Dataset**: `bitcoin-mainnet-utxo-gad-v2.0` (`bitcoin_mainnet_gad_v2.0`)
- **Chế độ quan sát xuất dữ liệu (`observation_mode`)**: `confirmed_block`
- **Định dạng lưu trữ**: Apache Parquet (`pyarrow`) — bảo toàn kiểu số nguyên/thực và `NaN` chuẩn xác.
- **Nhãn giám sát (`Supervised AML Labels`)**: **KHÔNG CÓ** (Phục vụ *Unsupervised Graph Anomaly Detection*; tuyệt đối không gán nhãn `Normal`/`Licit`/`Illicit` giả).

## 1. Quy Mô Tập Dữ Liệu & Phạm Vi Khối

- **Khoảng Block đã xác nhận (`in_best_chain = 1`)**: `976995` $\rightarrow$ `978725` (`16` blocks).
- **Target transactions (`cohort_role = 'target'`)**: **`63,832`**
- **Context-only nodes (`cohort_role = 'context_only'`)**: **`53,538`** (`2` giao dịch đầy đủ + `53,536` nút tham chiếu UTXO cha).
- **Tổng số nút trên đồ thị (`node_mapping.parquet`)**: **`117,370`**
- **Tổng số cạnh tiêu thụ UTXO có hướng (`edges.parquet`)**: **`115,654`** (`previous_tx -> spending_tx`).
- **Tỷ lệ cạnh nội bộ giữa các giao dịch đã tải đầy đủ (`internal_edge_ratio`)**: `40.9921%` (`47,409 / 115,654`).
- **Số thành phần liên thông yếu (`Weakly Connected Components`)**: `14,104` (thành phần lớn nhất: `19,004` nút; nút target cô lập: `16`).
- **Độ phủ cạnh đầu vào UTXO (`graph_input_edge_coverage_ratio`)**: `100.0000%` (`0` liên kết cha bị cắt theo ngân sách context).

## 2. Độ Đầy Đủ Đặc Trưng (`27` Đặc Trưng Tái Tạo Được)

- **Tổng số bản ghi `features.parquet`**: `63,834` (`63,818` giao dịch thường + `16` giao dịch `coinbase`).
- **Độ đầy đủ 27/27 đặc trưng trên giao dịch thường (`non-coinbase`)**: **`100.00%` (`63,818 / 63,818`)**.
- **Chính sách dữ liệu khuyết**: Không ép giá trị khuyết về `0`. Riêng `coinbase` (`is_coinbase = 1`) để `NaN` có chủ đích tại 7 đặc trưng giá trị đầu vào & phí (`fee_sats`, `fee_rate_sat_vb`, `total_input_sats`, `avg/std/max/min_input_sats`, `fee_to_input_ratio` = 8 trường liên quan đầu vào/phí).

## 3. Kiểm Chứng Chống Rò Rỉ Tương Lai (`Temporal Leakage Audit`)

- `future_block_utxo_edges`: `0` (PASS)
- `historical_tx_with_fabricated_mempool_timestamp`: `0` (PASS)
- `mempool_snapshots_with_block_height_leak`: `0` (PASS)
- `forbidden_future_or_label_feature_hits`: `0` (PASS)

## 4. Giới Hạn Đã Biết (Known Limitations)

1. Bậc đồ thị quan sát được (`observed_utxo_in_degree_at_cutoff`, `observed_ancestor_2hop_count_at_cutoff`) phản ánh đồ thị con đã thu thập đến `prediction_cutoff`, không đồng nhất với toàn bộ lịch sử chuỗi khối từ năm 2009.
2. Không gom cụm địa chỉ chủ sở hữu (zero common-input-ownership / address-reuse heuristics) và không phân tách đâu là payment output hay change output.
3. Điểm bất thường đồ thị không giám sát (ở giai đoạn huấn luyện sau này) chỉ phản ánh bất thường cấu trúc/kỹ thuật so với phân phối chuẩn, **không đồng nghĩa với hành vi rửa tiền hay giao dịch bất hợp pháp**.
