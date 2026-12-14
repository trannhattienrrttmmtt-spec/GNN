# Báo Cáo Phân Tích Khám Phá Dữ Liệu Bitcoin Mainnet Đa Ngày (`eda_report.md`)

- **Phiên bản Dataset**: `bitcoin-mainnet-utxo-gad-v3.0-multiday`
- **Phạm vi thời gian**: **`12.111` ngày** (`2026-11-22T04:41Z` → `2026-12-04T07:22Z`, `16` khối nguyên vẹn)
- **Tổng số nút đồ thị**: **`117,370`** (`63,816` giao dịch `target` thường + `16` `coinbase` + `53,536` nút tham chiếu `stub_reference`)

---

## 1. Phân Phối Độ Lệch Mạnh (Heavy-Tail Distributions) & Giá Trị Khuyết

Trên dữ liệu tài chính thực tế của Bitcoin Mainnet, các đại lượng giá trị satoshis, phí và bậc UTXO có độ lệch dương rất lớn (*Lưu ý khoa học: các giao dịch có giá trị lớn, phí cao hoặc gộp hàng trăm UTXO như ví sàn giao dịch/mining pool là hiện tượng kỹ thuật bình thường của mạng Bitcoin, tuyệt đối **không** đồng nghĩa với giao dịch bất hợp pháp*):

| Đặc trưng | Mean | Median (`P50`) | `P99` | Max | Skewness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `min_input_sats` | `90,890,378.07` | `38,345.50` | `789,106,142.70` | `476,166,542,613.00` | `138.52` |
| `avg_input_sats` | `102,072,291.17` | `40,300.00` | `933,385,764.90` | `476,166,542,613.00` | `124.26` |
| `number_of_outputs` | `2.33` | `2.00` | `10.00` | `1,455.00` | `102.06` |
| `fee_rate_sat_vb` | `1.61` | `0.12` | `13.17` | `2,000.00` | `91.60` |
| `std_input_sats` | `19,435,085.52` | `0.00` | `14,560,113.00` | `124,356,512,462.00` | `77.27` |
| `std_output_sats` | `59,017,021.75` | `13,888.75` | `345,992,827.90` | `238,081,720,164.00` | `71.58` |
| `max_output_sats` | `144,265,117.40` | `40,648.00` | `958,982,968.05` | `476,164,991,386.00` | `66.76` |
| `max_input_sats` | `145,710,616.67` | `40,740.00` | `990,827,895.60` | `476,166,542,613.00` | `66.43` |

- **Đặc trưng hằng số trên tập giao dịch thường (`non-coinbase`)**: Duy nhất `is_coinbase` (`== 0` trên `100%` giao dịch thường) được loại khỏi ma trận đặc trưng mô hình để giữ đúng `26` đặc trưng biến thiên thực sự.
- **Đặc trưng trùng lặp tuyệt đối**: `1` cặp trùng giá trị tuyệt đối.

---

## 2. Các Cặp Đặc Trưng Có Quan Hệ Toán Học / Tương Quan Cao (`|r| >= 0.90`)

| Đặc trưng A | Đặc trưng B | Pearson $r$ | Spearman $\rho$ |
| :--- | :--- | :---: | :---: |
| `number_of_inputs` | `distinct_prev_tx_count` | `0.9599` | `0.9853` |
| `number_of_inputs` | `std_input_sats` | `0.0055` | `0.9876` |
| `number_of_inputs` | `observed_utxo_in_degree_at_cutoff` | `1.0000` | `1.0000` |
| `number_of_inputs` | `observed_ancestor_2hop_count_at_cutoff` | `0.9321` | `0.4164` |
| `fee_sats` | `fee_rate_sat_vb` | `0.6356` | `0.9826` |
| `total_input_sats` | `total_output_sats` | `1.0000` | `0.9998` |
| `total_input_sats` | `avg_input_sats` | `0.7384` | `0.9921` |
| `total_input_sats` | `max_input_sats` | `0.9983` | `0.9964` |
| `total_input_sats` | `min_input_sats` | `0.5780` | `0.9113` |
| `total_input_sats` | `avg_output_sats` | `0.9752` | `0.9956` |
| `total_input_sats` | `std_output_sats` | `0.9767` | `0.6845` |
| `total_input_sats` | `max_output_sats` | `0.9968` | `0.9984` |
| `total_output_sats` | `avg_input_sats` | `0.7384` | `0.9921` |
| `total_output_sats` | `max_input_sats` | `0.9983` | `0.9963` |
| `total_output_sats` | `min_input_sats` | `0.5780` | `0.9114` |
| `total_output_sats` | `avg_output_sats` | `0.9752` | `0.9957` |
| `total_output_sats` | `std_output_sats` | `0.9767` | `0.6853` |
| `total_output_sats` | `max_output_sats` | `0.9968` | `0.9986` |
| `transaction_size_bytes` | `transaction_weight_wu` | `0.9257` | `0.8547` |
| `transaction_size_bytes` | `vsize_vb` | `0.9257` | `0.8597` |
| `transaction_weight_wu` | `vsize_vb` | `1.0000` | `0.9982` |
| `distinct_prev_tx_count` | `std_input_sats` | `0.0061` | `0.9767` |
| `distinct_prev_tx_count` | `observed_utxo_in_degree_at_cutoff` | `0.9599` | `0.9853` |
| `distinct_prev_tx_count` | `observed_ancestor_2hop_count_at_cutoff` | `0.9690` | `0.4263` |
| `avg_input_sats` | `max_input_sats` | `0.7386` | `0.9972` |
| `avg_input_sats` | `min_input_sats` | `0.9570` | `0.9375` |
| `avg_input_sats` | `avg_output_sats` | `0.7286` | `0.9875` |
| `avg_input_sats` | `max_output_sats` | `0.7297` | `0.9914` |
| `std_input_sats` | `observed_utxo_in_degree_at_cutoff` | `0.0055` | `0.9876` |
| `max_input_sats` | `min_input_sats` | `0.5786` | `0.9199` |
| `max_input_sats` | `avg_output_sats` | `0.9735` | `0.9917` |
| `max_input_sats` | `std_output_sats` | `0.9778` | `0.6919` |
| `max_input_sats` | `max_output_sats` | `0.9963` | `0.9953` |
| `min_input_sats` | `avg_output_sats` | `0.5768` | `0.9073` |
| `min_input_sats` | `max_output_sats` | `0.5685` | `0.9116` |
| `avg_output_sats` | `std_output_sats` | `0.9278` | `0.6439` |
| `avg_output_sats` | `max_output_sats` | `0.9778` | `0.9953` |
| `std_output_sats` | `max_output_sats` | `0.9810` | `0.6868` |
| `min_output_sats` | `op_return_output_count` | `-0.0332` | `-0.9776` |
| `observed_utxo_in_degree_at_cutoff` | `observed_ancestor_2hop_count_at_cutoff` | `0.9321` | `0.4164` |

- **Giải thích cơ học**:
  1. `transaction_weight_wu`, `vsize_vb = ceil(weight_wu / 4)` và `transaction_size_bytes` có quan hệ tuyến tính trực tiếp theo chuẩn BIP-141.
  2. `number_of_inputs`, `distinct_prev_tx_count` và `observed_utxo_in_degree_at_cutoff` tương quan chặt vì mỗi đầu vào `vin` của giao dịch thường tiêu thụ đúng 1 outpoint UTXO quá khứ.
  3. Các thành phần cực trị đầu vào/đầu ra (`total_input_sats`, `max_input_sats`, `avg_input_sats`) liên kết chặt trên đa số giao dịch chỉ có 1–2 đầu vào.

---

## 3. Cấu Trúc Đồ Thị UTXO Nhân Quả & Biểu Đồ Đã Xuất

- **Tổng cạnh tiêu thụ UTXO (`edges.parquet`, multigraph)**: `115,654` cạnh.
- **Cạnh PyG khử trùng có hướng (`previous_tx -> spending_tx`)**:
  - Đồ thị đầy đủ có `stub_reference`: **`105,913`** cạnh (`63,816` nút target có cạnh vào).
  - Đồ thị chỉ giữ `full` nodes (`Full-Node-Only`): **`46,715`** cạnh (`45,712` nút target có cha nằm ngay trong các khối đã thu thập).
- **Biểu đồ thực tế đã lưu**:
  - [fig_eda_1_heavy_tail_distributions.png](file:///C:/Users/Admin/Elliptic-GNN/results/real_bitcoin_anomaly/figures/fig_eda_1_heavy_tail_distributions.png)
  - [fig_eda_2_correlation_heatmap.png](file:///C:/Users/Admin/Elliptic-GNN/results/real_bitcoin_anomaly/figures/fig_eda_2_correlation_heatmap.png)
  - [fig_eda_3_multiday_window_drift_and_graph.png](file:///C:/Users/Admin/Elliptic-GNN/results/real_bitcoin_anomaly/figures/fig_eda_3_multiday_window_drift_and_graph.png)
