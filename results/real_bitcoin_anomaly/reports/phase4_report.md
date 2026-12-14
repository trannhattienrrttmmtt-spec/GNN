# Báo Cáo Nghiên Cứu Phase 4 — Phát Hiện Giao Dịch Bitcoin Bất Thường Không Giám Sát & Đối Chứng GNN (`phase4_report.md`)

- **Thời điểm hoàn thành (UTC)**: `2026-12-06T16:39:20.335598+00:00`
- **Phiên bản Dataset**: `bitcoin-mainnet-utxo-gad-v3.0-multiday` (**`63.832` giao dịch mục tiêu đã xác nhận**, `117.370` tổng nút, `115.654` cạnh UTXO trên `16` khối trải rộng **`12.111` ngày**)
- **Thiết bị huấn luyện**: `NVIDIA GeForce RTX 3050 Laptop GPU` (`Peak RAM = 215.57 MiB`, `Peak VRAM = 478.83 MiB`)
- **Kiểm thử tự động toàn dự án**: **`104/104 PASS` (`0 FAIL`, `0 ERROR`)** trên `20` module kiểm thử.

> [!IMPORTANT]
> **Nguyên tắc diễn giải khoa học**: Toàn bộ điểm bất thường và phân vị (`P95`, `P99`, `P99.5`) dưới đây chỉ đo **mức độ hiếm về mặt kỹ thuật và cấu trúc UTXO** so với phân phối tham chiếu lịch sử trên Bitcoin Mainnet — tuyệt đối **không phải xác suất rửa tiền (`AML probability`)** và không gán nhãn `Illicit`/`Licit`.

---

## 1. Bảng Đối Chứng 5 Seeds (`42, 100, 777, 999, 2024`, `ddof=1`) — `A1` đến `A5`

| Cấu hình | Tham số | Val Score (`Mean ± SD`) | Test Score (`Mean ± SD`) | Test Alert @ `Val P99` | Spearman $\rho$ (5 seeds) | Top-1% Jaccard | Test Batch Latency (`9.997` txs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A1_IsolationForest` | `200 trees` | `0.3987 ± 0.0022` | `0.4459 ± 0.0014` | `2.06%` | `0.9101` | `0.8303` | `78.82 ms` |
| `A2_MLP_AE` | `9066` | `0.0021 ± 0.0002` | `0.0058 ± 0.0007` | `1.70%` | `0.7483` | `0.4834` | `5.14 ms` |
| `A2_PM_MLP_ParamMatched` | `14090` | `0.0015 ± 0.0001` | `0.0038 ± 0.0009` | `1.76%` | `0.6519` | `0.4777` | `6.27 ms` |
| `A3_GraphSAGE_AE` | `12906` | `0.0269 ± 0.0033` | `0.0758 ± 0.0140` | `1.92%` | `0.7876` | `0.7200` | `13.94 ms` |
| `A3_FullOnly_GraphSAGE` | `12906` | `0.0254 ± 0.0028` | `0.0685 ± 0.0061` | `1.78%` | `0.7868` | `0.7395` | `13.39 ms` |
| `A4_GraphSAGE_NoMP_Retrained` | `12906` | `0.0265 ± 0.0024` | `0.0523 ± 0.0047` | `1.83%` | `0.8270` | `0.6949` | `12.75 ms` |
| `A5_GraphSAGE_Frozen_NoEdge` | `12906` | `0.0730 ± 0.0099` | `0.1323 ± 0.0161` | `5.46%` | `0.6361` | `0.4046` | `13.00 ms` |

*(Ghi chú: `A1` đo `-score_samples` của Isolation Forest; `A2..A5` đo sai số tái tạo trung bình bình phương có mặt nạ `Masked MSE` trên cùng không gian 26 đặc trưng chuẩn hóa).*

---

## 2. Kết Luận Khoa Học Trung Thực Từ Nghiên Cứu Đối Chứng (`Ablation Study`)

1. **Vì sao MSE tự tái tạo của `MLP` (`A2 = 0.0058`, `A2_PM = 0.0038`) thấp hơn `GraphSAGE` (`A3 = 0.0758`)?**:
   - Đúng như cảnh báo phương pháp luận ở Mục 14 (*"Reconstruction loss thấp không tự chứng minh phát hiện bất thường tốt"*): `MLP` và `No-MP` (`A4 = 0.0523`) chỉ nén chính 26 đặc trưng nội tại $x_v \to z_v \to \hat{x}_v$ của bản thân nút $v$, trong khi `Causal GraphSAGE` (`A3`) buộc biểu diễn ẩn 16 chiều $z_v$ phải hòa trộn thông tin từ các giao dịch tổ tiên UTXO tiền nhiệm $u \in \mathcal{N}_{\text{in}}(v)$.
2. **Ba bằng chứng định lượng chứng minh `Causal GraphSAGE` thực sự khai thác cấu trúc đồ thị UTXO**:
   - **Bằng chứng 1 — Nhiễu xóa cạnh lúc suy luận (`A3` vs `A5`)**: Trên cùng bộ trọng số `A3` đã đóng băng, khi rút bỏ các cạnh UTXO ở thời điểm suy luận (`A5`), sai số tái tạo trên Test tăng vọt **`+74,5%` (`0.0758 -> 0.1323`)**, tỷ lệ cảnh báo ở ngưỡng `Val P99` bị phóng đại gấp **`2,84` lần (`1.92% -> 5.46%`)** và độ ổn định Top-1% sụt giảm từ `0.7200` xuống `0.4046`.
   - **Bằng chứng 2 — Độ ổn định xếp hạng Top-1% vượt trội qua 5 seeds**: Dù có thêm biến thiên từ láng giềng, danh sách `1%` giao dịch bất thường cao nhất của `A3` đạt **Top-1% Jaccard = `0.7200 ± 0.0254`** (`A3_FullOnly` đạt **`0.7395 ± 0.0276`**), cao hơn hẳn `MLP` `A2` (`0.4834`) và `MLP khớp tham số` `A2_PM` (`0.4777`) tới **`+23,7` – `+26,2` điểm phần trăm**!
   - **Bằng chứng 3 — Độ nhạy với bất thường ngữ cảnh cha–con UTXO (`Synthetic Stress Benchmark` tách biệt hoàn toàn với dữ liệu thật)**:

| Bài kiểm tra độ nhạy có kiểm soát *(Synthetic Benchmark — Không phải nhãn AML)* | Số nút thử | Tỷ số tăng điểm trung vị (`MLP`) | Tỷ số tăng điểm trung vị (`GraphSAGE`) | Tỷ lệ vượt `Val P99` (`MLP`) | Tỷ lệ vượt `Val P99` (`GraphSAGE`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `SYNTH_1_Node_Feature_Spike_4SD` | `200` | `398.11x` | `31.99x` | `100.0%` | `100.0%` |
| `SYNTH_2_Upstream_UTXO_Parent_Shock_5SD` | `200` | `1.00x` | `13.39x` | `0.5%` | `99.0%` |
| `SYNTH_3_Inference_UTXO_Context_Removal` | `200` | `1.00x` | `1.42x` | `0.5%` | `1.5%` |

   - Ở `SYNTH_2` (gây nhiễu `+5 SD` lên cha UTXO trong khi giữ nguyên 100% đặc trưng nút con): `MLP` mù hoàn toàn (`1.00x`, chỉ `0.5%` vượt `Val P99`), trong khi **`Causal GraphSAGE` nâng điểm bất thường trung vị gấp `13,39` lần và phát hiện `99,0%` (`198/200`) ở ngưỡng `Val P99`**.

---

## 3. Sáu Nghiên Cứu Tình Huống Giao Dịch Bitcoin Thật Trên Tập Test (`case_studies.csv`)

| Mã Case | TXID (Rút gọn) | Block | Phân vị `IF` | Phân vị `MLP` | Phân vị `GraphSAGE` | `In / Out` | Top-3 Đặc trưng đóng góp Residual (`GraphSAGE`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `CASE_1_HIGH_ANOMALY_SCORE` | `8f05573b3b15…` | `#978,723` | `99.93%` | `99.98%` | **`99.98%`** | `500 / 1` | `{"input_to_output_count_ratio": 52.0806, "number_of_inputs": 39.4838, "observed_utxo_in_degree_at_cutoff": 38.4843}` |
| `CASE_2_MEDIUM_ANOMALY_NEAR_P95` | `ed7ab144923c…` | `#978,724` | `94.35%` | `93.03%` | **`94.99%`** | `4 / 2` | `{"std_input_sats": 1.0736, "observed_ancestor_2hop_count_at_cutoff": 1.051, "rbf_signaled": 0.6701}` |
| `CASE_3_LOW_TYPICAL_SCORE_P50` | `6eb60ae86562…` | `#978,724` | `79.10%` | `77.52%` | **`50.00%`** | `1 / 1` | `{"fee_to_input_ratio": 0.0149, "std_output_sats": 0.0114, "fee_rate_sat_vb": 0.0095}` |
| `CASE_4_IFOREST_VS_GRAPHSAGE_DISAGREEMENT` | `1a9412414d2d…` | `#978,723` | `0.00%` | `8.00%` | **`48.20%`** | `1 / 2` | `{"observed_ancestor_2hop_count_at_cutoff": 0.0238, "vsize_vb": 0.0073, "transaction_weight_wu": 0.0071}` |
| `CASE_5_HIGH_SCORE_RICH_ANCESTOR_CONTEXT` | `f8e304053264…` | `#978,725` | `99.77%` | `99.98%` | **`99.93%`** | `90 / 28` | `{"number_of_inputs": 41.2697, "observed_utxo_in_degree_at_cutoff": 37.2776, "distinct_prev_tx_count": 5.0131}` |
| `CASE_6_HIGH_SCORE_LIMITED_GRAPH_CONTEXT` | `a686441eae65…` | `#978,724` | `99.18%` | `99.87%` | **`99.79%`** | `5 / 1` | `{"observed_ancestor_2hop_count_at_cutoff": 3.9522, "distinct_prev_tx_count": 3.6355, "input_to_output_count_ratio": 3.0771}` |

- Ví dụ điển hình: `CASE_1` (`8f05573b3b15...` ở Block `#978,723`) là một giao dịch gom **`500` đầu vào UTXO về duy nhất `1` đầu ra** (`73.536` vBytes, mức phí cực thấp `0,16 sat/vB`) — cả 3 mô hình đều xếp ở phân vị **`99,93% – 99,98%`**, với 3 phần dư tái tạo lớn nhất chỉ đích danh `input_to_output_count_ratio`, `number_of_inputs` và `observed_utxo_in_degree_at_cutoff` *(đặc trưng kỹ thuật điển hình của nghiệp vụ gom UTXO / consolidation, không khẳng định bất hợp pháp)*.

---

## 4. Kiểm Thử Sẵn Sàng Vận Hành Thực Tế Trên Block Mới Ngoài Tập Dữ Liệu (`Block #979,024`)

Module [inference.py](file:///C:/Users/Admin/Elliptic-GNN/bitcoin_anomaly/inference.py) đã được kiểm chứng:
1. **Không lệch Huấn luyện – Phục vụ (`0` Training-Serving Skew)**: Điểm số chấm lẻ từng đồ thị con 2-hop khớp tuyệt đối (`sai số < 1e-5`) với `predictions/anomaly_scores.parquet`.
2. **Từ chối an toàn Mempool & Coinbase**: Giao dịch mempool thực tế `903bd3100895deda…` bị từ chối đúng quy tắc (`UnconfirmedMempoolTxRejectedError`).
3. **Chấm điểm trực tiếp 3 giao dịch đã xác nhận thuộc Block mới `#979,024`** (`299` blocks sau tập Test):

| TXID (Block `#979,024`) | Block | `GraphSAGE` Score (Pct) | `MLP` Pct | `IF` Pct | Mức cảnh báo tương đối | Độ trễ suy luận |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| `30a698c18b69ed…` | `#979,024` | `0.2395` (`96.1%`) | `97.6%` | `98.4%` | `BROAD_RELATIVE_ALERT (>= Val P95)` | `169.64 ms` |
| `5774daf324bdbf…` | `#979,024` | `0.0781` (`91.7%`) | `94.1%` | `90.5%` | `WITHIN_TYPICAL_REFERENCE_RANGE (< Val P95)` | `12.61 ms` |
| `6c15a1b71d8077…` | `#979,024` | `0.0302` (`86.1%`) | `94.5%` | `90.0%` | `WITHIN_TYPICAL_REFERENCE_RANGE (< Val P95)` | `12.95 ms` |

---

## 5. Danh Mục Biểu Đồ & Sẵn Sàng Cho Giai Đoạn XAI Tiếp Theo

- **Biểu đồ đã xuất**:
  - [fig_eda_1_heavy_tail_distributions.png](file:///C:/Users/Admin/Elliptic-GNN/results/real_bitcoin_anomaly/figures/fig_eda_1_heavy_tail_distributions.png)
  - [fig_eda_2_correlation_heatmap.png](file:///C:/Users/Admin/Elliptic-GNN/results/real_bitcoin_anomaly/figures/fig_eda_2_correlation_heatmap.png)
  - [fig_eda_3_multiday_window_drift_and_graph.png](file:///C:/Users/Admin/Elliptic-GNN/results/real_bitcoin_anomaly/figures/fig_eda_3_multiday_window_drift_and_graph.png)
  - [fig_phase4_1_score_distributions.png](file:///C:/Users/Admin/Elliptic-GNN/results/real_bitcoin_anomaly/figures/fig_phase4_1_score_distributions.png)
  - [fig_phase4_2_ablation_and_stability.png](file:///C:/Users/Admin/Elliptic-GNN/results/real_bitcoin_anomaly/figures/fig_phase4_2_ablation_and_stability.png)
- **Mức độ sẵn sàng cho XAI**: Toàn bộ gói mô hình trong `results/real_bitcoin_anomaly/models/` đã đóng gói sẵn phần dư tái tạo theo từng đặc trưng (26 chiều), kiến trúc `CausalGraphSAGEAutoencoder` khả vi trên đồ thị con 2-hop (sẵn sàng cho GNNExplainer / Integrated Gradients) và `IsolationForest` (sẵn sàng cho TreeSHAP).
