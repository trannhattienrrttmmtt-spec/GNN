# Báo Cáo Phase 5 (Nhánh B) — Giải Thích Phát Hiện Giao Dịch Bitcoin Bất Thường Không Giám Sát (`phase5_bitcoin_report.md`)

- **Thời điểm tạo (UTC)**: `2026-12-06T21:27:02.260352+00:00`
- **Dataset**: `bitcoin-mainnet-utxo-gad-v3.0-multiday` (`63.832` confirmed target txs, `117.370` nodes, `115.654` UTXO edges, `26` active features)
- **Model Bundle**: `bitcoin-mainnet-gad-v3-multiday-5seeds` (Seed 42 cố định)

> [!IMPORTANT]
> **Nguyên tắc diễn giải**: Phần dư tái tạo (`reconstruction residual`), điểm quy kết `Integrated Gradients` và `IsolationForest SHAP` chỉ giải thích **vì sao mô hình gán điểm hiếm kỹ thuật/cấu trúc cao hay thấp**, tuyệt đối **không phải bằng chứng rửa tiền hay xác suất phạm pháp (`AML probability`)**.

---

## 1. Phase 5D — Phân Rã Sai Số Tái Tạo `26` Chiều (`CausalGraphSAGEAutoencoder`)

- Sai số đối chiếu tối đa giữa tổng đóng góp `sum_j loss_contribution_j` và `anomaly_scores.parquet` trên `512` giao dịch Validation: **`8.88e-16`**.
- Sai số tổng tỷ trọng phần trăm so với `100.0%` (khi `score > 0`): **`2.84e-14`**.
- Đặc trưng nhị phân không bị biến đổi ngược thành số thực vô nghĩa; các đặc trưng đếm/satoshi biến đổi ngược luôn không âm (`>= 0`).

---

## 2. Phase 5E — Giải Thích Điểm Bất Thường Vô Hướng Trên Đồ Thị Nhân Quả UTXO

- Tách bạch rõ hai phép đo đầu vào:
  1. `Integrated_Gradients_FixedRef` (giữ cố định vector tham chiếu tái tạo $x^{\text{orig}}_v$, chỉ dịch chuyển đầu vào encoder về trung vị Train $b_{\text{med}}$): sai số bảo toàn tích phân tối đa **`1.20e-06`**.
  2. `Integrated_Gradients_JointScore` (dịch chuyển đồng thời đầu vào và tham chiếu tái tạo về giao dịch trung vị Train $b_{\text{med}}$): sai số bảo toàn tích phân tối đa **`1.50e-06`**.
  3. `Causal_Edge_IG`: sai số bảo toàn tích phân giữa đồ thị đầy đủ và không cạnh (`A3 - A5`) tối đa **`1.20e-06`**.
- Đánh giá trung thực `GNNExplainer` cho Graph Autoencoder: `GNNExplainer` phân lớp nhị phân mặc định không áp dụng được; ngay cả khi điều chỉnh hàm mục tiêu sang hồi quy điểm vô hướng (`ScalarScoreGNNExplainer`), phương pháp tối ưu mask ngẫu nhiên chậm hơn và kém trung thực/ổn định hơn so với **Phân rã phần dư tái tạo trực tiếp + `Integrated Gradients`**.

---

## 3. Phase 5F — Giải Thích `IsolationForest`

- Kiểm toán `shap.TreeExplainer(iforest)`: giải thích **tổng độ sâu đường đi trên cây** (chênh lệch tối đa so với `-score_samples` là **`15.4592`**, tương quan hạng nghịch $\rho = -1.0000$ do hàm mũ $2^{-E[h]/c(n)}$).
- Triển khai `PermutationExplainer` trực tiếp trên `anomaly_score(X) = -iforest.score_samples(X)` (`128` mẫu nền Train): đạt tính cộng được chính xác tuyệt đối với sai số tối đa **`1.55e-15` (`PASS`)**.

---

## 4. Kết Quả Feature Fidelity & Edge Fidelity Trên Bitcoin Mainnet

### 4.1 Feature Fidelity
| Mô hình | Phương pháp | Ngân sách | Top ΔScore (Có dấu) | Top \|ΔScore\| | Random \|ΔScore\| (`Mean ± SD`) | Bottom \|ΔScore\| | Tỷ số Top/Random | Win Rate | Đánh giá |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Bitcoin_GraphSAGE_AE` | `Reconstruction_SqError_Contribution` | `10%` (`3`) | `+1.6754` | `1.8708` | `1.2393 ± 0.2827` | `0.7672` | `1.51x` | `40.6%` | `LIMITED` |
| `Bitcoin_GraphSAGE_AE` | `Reconstruction_SqError_Contribution` | `20%` (`6`) | `+0.0151` | `1.7484` | `2.1945 ± 0.2254` | `1.4696` | `0.80x` | `12.5%` | `LIMITED` |
| `Bitcoin_GraphSAGE_AE` | `Reconstruction_SqError_Contribution` | `50%` (`13`) | `-0.8952` | `1.5117` | `3.1794 ± 0.3775` | `2.6030` | `0.48x` | `15.6%` | `LIMITED` |
| `Bitcoin_GraphSAGE_AE` | `Integrated_Gradients_JointScore` | `10%` (`3`) | `+2.7427` | `2.7427` | `1.2393 ± 0.2827` | `0.0043` | `2.21x` | `87.5%` | `PASS` |
| `Bitcoin_GraphSAGE_AE` | `Integrated_Gradients_JointScore` | `20%` (`6`) | `+1.1974` | `2.1665` | `2.1945 ± 0.2254` | `0.0988` | `0.99x` | `65.6%` | `LIMITED` |
| `Bitcoin_GraphSAGE_AE` | `Integrated_Gradients_JointScore` | `50%` (`13`) | `-0.4289` | `1.8774` | `3.1794 ± 0.3775` | `0.9826` | `0.59x` | `50.0%` | `LIMITED` |
| `Bitcoin_GraphSAGE_AE` | `Integrated_Gradients_FixedRef` | `10%` (`3`) | `+10.0557` | `10.0557` | `0.7906 ± 0.2887` | `0.0017` | `12.72x` | `100.0%` | `PASS` |
| `Bitcoin_GraphSAGE_AE` | `Integrated_Gradients_FixedRef` | `20%` (`6`) | `+12.1636` | `12.1636` | `1.7005 ± 0.4108` | `0.0801` | `7.15x` | `100.0%` | `PASS` |
| `Bitcoin_GraphSAGE_AE` | `Integrated_Gradients_FixedRef` | `50%` (`13`) | `+12.6355` | `12.6592` | `5.3746 ± 1.3079` | `0.4859` | `2.36x` | `90.6%` | `PASS` |
| `Bitcoin_GraphSAGE_AE` | `ScalarScore_GNNExplainer_Mask` | `10%` (`3`) | `+8.0132` | `8.0132` | `0.7906 ± 0.2887` | `0.0617` | `10.14x` | `68.8%` | `PASS` |
| `Bitcoin_GraphSAGE_AE` | `ScalarScore_GNNExplainer_Mask` | `20%` (`6`) | `+12.1099` | `12.1099` | `1.7005 ± 0.4108` | `0.1088` | `7.12x` | `87.5%` | `PASS` |
| `Bitcoin_GraphSAGE_AE` | `ScalarScore_GNNExplainer_Mask` | `50%` (`13`) | `+13.7876` | `13.7876` | `5.3746 ± 1.3079` | `0.4489` | `2.57x` | `87.5%` | `PASS` |
| `Bitcoin_IsolationForest` | `PermutationSHAP_ExactScore` | `10%` (`3`) | `-0.0392` | `0.0393` | `0.0106 ± 0.0014` | `0.0019` | `3.73x` | `68.8%` | `PASS` |
| `Bitcoin_IsolationForest` | `PermutationSHAP_ExactScore` | `20%` (`6`) | `-0.0800` | `0.0803` | `0.0224 ± 0.0022` | `0.0049` | `3.58x` | `75.0%` | `PASS` |
| `Bitcoin_IsolationForest` | `PermutationSHAP_ExactScore` | `50%` (`13`) | `-0.1526` | `0.1533` | `0.0653 ± 0.0050` | `0.0066` | `2.35x` | `78.1%` | `PASS` |

### 4.2 Edge Fidelity
| Phương pháp | Chế độ nhiễu | Ngân sách cạnh | Top ΔScore (Có dấu) | Top \|ΔScore\| | Random \|ΔScore\| (`Mean ± SD`) | Tỷ số Top/Random | Win Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Causal_Edge_IG` | `direct_message_passing_only_fixed_features` | `20%` | `+0.0795` | `0.0795` | `0.0258 ± 0.0208` | `3.08x` | `43.8%` |
| `Causal_Edge_IG` | `direct_message_passing_only_fixed_features` | `50%` | `+0.0795` | `0.0795` | `0.0409 ± 0.0221` | `1.94x` | `43.8%` |
| `Causal_Edge_IG` | `end_to_end_edge_and_graph_derived_features` | `20%` | `-0.0533` | `0.3799` | `0.3124 ± 0.0146` | `1.22x` | `43.8%` |
| `Causal_Edge_IG` | `end_to_end_edge_and_graph_derived_features` | `50%` | `-0.0972` | `0.4588` | `0.3950 ± 0.0146` | `1.16x` | `43.8%` |
| `Leave_One_Out_Edge_Delta` | `direct_message_passing_only_fixed_features` | `20%` | `+0.0795` | `0.0795` | `0.0258 ± 0.0208` | `3.08x` | `43.8%` |
| `Leave_One_Out_Edge_Delta` | `direct_message_passing_only_fixed_features` | `50%` | `+0.0795` | `0.0795` | `0.0409 ± 0.0221` | `1.94x` | `43.8%` |
| `ScalarScore_GNNExplainer_EdgeMask` | `direct_message_passing_only_fixed_features` | `20%` | `+0.0761` | `0.0761` | `0.0258 ± 0.0208` | `2.95x` | `28.1%` |
| `ScalarScore_GNNExplainer_EdgeMask` | `direct_message_passing_only_fixed_features` | `50%` | `+0.0761` | `0.0761` | `0.0409 ± 0.0221` | `1.86x` | `28.1%` |

---

## 5. Online XAI Smoke Test Trên Giao Dịch Mới Ngoài Tập Train/Val/Test

- Đối chiếu Offline vs Online (`5` giao dịch Validation): sai số điểm = `0.00e+00`, sai số `%` tái tạo = `0.00e+00`, sai số IG = `0.00e+00`.
- Toàn bộ `6/6` rào chắn an toàn (`invalid TXID`, `coinbase`, `unconfirmed mempool`, `missing feature`, `incompatible schema`, `insufficient context policy`): **`True`**.

| TXID Ngoài Tập (Confirmed) | Block | GraphSAGE Score (Pct) | API Network Latency | Model + XAI Latency (Cold) | Lần gọi 2 Cache Hit (Warm Latency) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `30a698c18b69ed…` | `#979,024` | `0.2395` (`96.1%`) | `689.1 ms` | `1152.01 ms` | `True` (`103.81 ms`) |
| `5774daf324bdbf…` | `#979,024` | `0.0781` (`91.7%`) | `372.1 ms` | `1518.62 ms` | `True` (`77.03 ms`) |
| `6c15a1b71d8077…` | `#979,024` | `0.0302` (`86.1%`) | `372.0 ms` | `1273.22 ms` | `True` (`73.28 ms`) |
