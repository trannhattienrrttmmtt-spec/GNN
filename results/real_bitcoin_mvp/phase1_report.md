# Báo Cáo Kỹ Thuật Phase 1 — Real Bitcoin Transaction Explorer

- **Dự án**: `Elliptic-GNN` (`C:\Users\Admin\Elliptic-GNN`)
- **Giai đoạn**: Phase 1 — Data Ingestion, Normalization, Observable Feature Extraction & UTXO Graph Visualization
- **Thời điểm kiểm chứng**: `2026-12-02 14:27:17 UTC`

---

## 1. Tổng quan Kiến trúc Đã Triển Khai

Phase 1 bổ sung chế độ **Phân tích giao dịch Bitcoin thực tế (`₿  Bitcoin thực tế` / `Live Bitcoin Explorer`)** hoàn toàn độc lập bên cạnh chế độ nghiên cứu **Elliptic Research Dataset** sẵn có:

| Module | Đường dẫn | Vai trò chính |
| :--- | :--- | :--- |
| **API Client** | `bitcoin_api_client.py` | Tải dữ liệu HTTPS từ allowlist cố định (`mempool.space`, fallback `blockstream.info`), kiểm tra TXID 64-hex, giới hạn tốc độ, retry exponential backoff, cache phân tầng TTL |
| **Transaction Parser** | `bitcoin_transaction_parser.py` | Chuẩn hóa giao dịch về số nguyên `satoshis` (`1 BTC = 100.000.000 sats`), xử lý an toàn giao dịch `coinbase`, `unconfirmed`, thiếu `prevout`, `OP_RETURN`, `P2PK` |
| **Feature Extractor** | `bitcoin_feature_extractor.py` | Trích xuất 15 đặc trưng on-chain quan sát được, giữ nguyên `None` khi thiếu dữ liệu, tách biệt hoàn toàn với `AF_feature_0..165` |
| **UTXO Graph Builder** | `bitcoin_graph_builder.py` | Xây dựng `networkx.MultiDiGraph` có hướng dựa trên bằng chứng chi tiêu UTXO trực tiếp (`vin_prevout` & `outspend`) và dựng đồ thị tương tác `Plotly` |
| **Streamlit Page** | `web/bitcoin_explorer_page.py` | Giao diện 6 phân khu (`Sections A–F`) đồng bộ Dark FinTech UI, không gọi vào bất kỳ checkpoint Elliptic RF/GAT nào |

---

## 2. Nhà cung cấp API & Các Endpoint Sử Dụng

1. **Nhà cung cấp chính (Primary)**: `https://mempool.space/api`
2. **Nhà cung cấp dự phòng (Fallback)**: `https://blockstream.info/api`
3. **Danh sách Endpoint chuẩn Esplora**:
   - `GET /tx/{txid}` — Tải cấu trúc giao dịch (`version`, `locktime`, `size`, `weight`, `fee`, `vin`, `vout`, `status`).
   - `GET /tx/{txid}/status` — Kiểm tra trạng thái xác nhận (`confirmed`, `block_height`, `block_time`).
   - `GET /tx/{txid}/outspends` — Truy vấn trạng thái chi tiêu của từng đầu ra UTXO (`spent`, `txid` tiêu thụ, `vin`).
4. **Cơ chế Bảo mật & Giới hạn**:
   - Chỉ chấp nhận `TXID` gồm đúng `64` ký tự thập lục phân (`^[0-9a-fA-F]{64}$`), từ chối URL tùy ý, từ chối mã số nguyên của Elliptic.
   - Allowlist HTTPS cố định trong mã nguồn; không cho phép người dùng truyền hostname/base URL.
   - Giới hạn cứng mỗi lần mở rộng đồ thị: `max_depth <= 2`, `max_nodes <= 30`, `max_api_requests <= 45` (trong UI giới hạn `35` requests).

---

## 3. Danh Sách 15 Observable Blockchain Features Đã Tính

1. `number_of_inputs` — Số lượng đầu vào UTXO (`vin`).
2. `number_of_outputs` — Số lượng đầu ra UTXO (`vout`).
3. `fee_sats` — Phí giao dịch tính bằng số nguyên satoshis (`None` nếu không đủ dữ liệu tính phí).
4. `fee_rate_sat_vb` — Mức phí trên mỗi virtual byte (`sat/vB`, chỉ tính khi `vsize = ceil(weight / 4) > 0` và `fee_sats` hợp lệ).
5. `total_input_sats` — Tổng giá trị đầu vào bằng satoshis (`None` đối với coinbase hoặc khi thiếu bất kỳ `prevout` nào).
6. `total_output_sats` — Tổng giá trị các UTXO đầu ra bằng satoshis.
7. `transaction_size` — Kích thước giao dịch thô (`bytes`).
8. `transaction_weight` — Trọng lượng giao dịch BIP-141 (`Weight Units`).
9. `is_coinbase` — Cờ xác định giao dịch phát hành khối mới.
10. `is_confirmed` — Trạng thái xác nhận trên chuỗi khối.
11. `has_segwit_witness` — Sự hiện diện của dữ liệu nhân chứng SegWit (`witness`).
12. `known_previous_transactions_count` — Số lượng TXID cha duy nhất cung cấp UTXO đầu vào.
13. `known_spending_transactions_count` — Số lượng TXID con duy nhất đã tiêu thụ UTXO đầu ra (`None` nếu chưa tải `outspends`).
14. `observed_graph_in_degree` — Bậc vào quan sát được trên đồ thị UTXO con.
15. `observed_graph_out_degree` — Bậc ra quan sát được trên đồ thị UTXO con.

> **Phân biệt học thuật**: 15 đặc trưng trên là các đại lượng đo trực tiếp từ giao thức Bitcoin công khai; chúng **không phải** và **không được ánh xạ** sang 166 đặc trưng ẩn danh `AF_feature_0 ... AF_feature_165` của bộ dữ liệu nghiên cứu Elliptic.

---

## 4. Kết Quả Kiểm Thử Tự Động (Unit Tests & Live Smoke Test)

### 4.1. Offline Unit Test Suite (Mocks & Fixtures — Không cần Internet)
Lệnh thực thi:
```powershell
python -m unittest -v tests.test_bitcoin_api_client tests.test_bitcoin_transaction_parser tests.test_bitcoin_graph_builder tests.test_bitcoin_feature_extractor tests.test_bitcoin_live_streamlit
```
- **Tổng số bài kiểm thử**: `23` tests trên 5 module test (+ `9` hạng mục kiểm thử hồi quy Elliptic Phase 2 = `32` bài kiểm tra tổng cộng).
- **Kết quả**: **23/23 PASS (`OK` trong `13.17s`)**, bao gồm:
  - Kiểm tra TXID hợp lệ / không hợp lệ / chèn URL / nhầm ID số của Elliptic.
  - Xử lý HTTP `404`, `429` (retry + fallback sang `blockstream.info`), `502`/`503`, `Timeout`, `ConnectionError`, JSON lỗi cấu trúc.
  - Chuyển đổi chính xác `Decimal` BTC ↔ integer `satoshis`.
  - Xử lý giao dịch `coinbase`, `unconfirmed` (không bịa `block_height`/`block_time`), thiếu `prevout`.
  - Hướng cạnh UTXO (`A -> B`), khử trùng lặp cùng một outpoint, giữ đa cạnh khi tiêu thụ nhiều outpoint khác nhau giữa cùng 2 giao dịch, và **không tạo cạnh giả** khi chỉ trùng địa chỉ.
  - Kiểm thử `Streamlit AppTest`: xác nhận `0` ngoại lệ trên mọi trang và xác minh `load_predictor` / `infer_time_prefix` của Elliptic có **`call_count == 0`** khi tra cứu dữ liệu Mainnet.

### 4.2. Live Mainnet Smoke Test
Lệnh thực thi:
```powershell
python results\real_bitcoin_mvp\run_live_smoke_test.py
```
- **Trạng thái**: **`PASS`** (lưu bằng chứng tại `results/real_bitcoin_mvp/live_smoke_test_result.json`).
- **TXID kiểm chứng**: `f4184fc596403b9d638783cf57adfe4c75c605f6356fbc91338530e9831e9e16` (Block `#170`, `2009-01-12 03:30:25 UTC`).
- **Kết quả thực tế từ `mempool.space`**:
  - `confirmed = True`, `block_height = 170`, `total_input_sats = 5,000,000,000` (`50 BTC`), `total_output_sats = 5,000,000,000` (`50 BTC`), `fee_sats = 0`.
  - Đồ thị UTXO xây dựng thành công: `4` nút thực tế, `3` cạnh có hướng (`1` cạnh vào từ coinbase Block `#9`, `2` cạnh ra tới các giao dịch tiêu thụ), chỉ tốn `6` HTTP requests.
- **Kết quả kiểm tra Fallback `blockstream.info`**: `reachable = True`, `confirmed = True`, `block_height = 170`.

---

## 5. Giới Hạn Dữ Liệu & Các Chức Năng Chưa Triển Khai (Dành cho Phase 2)

1. **Chưa cung cấp dự đoán AML (`Illicit`/`Licit`) trên dữ liệu Mainnet**: Các mô hình RF/GAT/GNN hiện tại của dự án được huấn luyện trên không gian 166 đặc trưng ẩn danh của Elliptic nên không tương thích đầu vào trực tiếp với giao dịch Bitcoin thô.
2. **Giới hạn phân tách tiền thừa (Change Output) & Định danh**: Giao thức Bitcoin không gắn nhãn đâu là đầu ra thanh toán thực và đâu là đầu ra tiền thừa (`change`), đồng thời một địa chỉ không đồng nhất với danh tính một cá nhân/tổ chức.
3. **Đồ thị lấy mẫu có giới hạn (Bounded Subgraph)**: Để tránh quá tải API công cộng, đồ thị chỉ mở rộng tối đa `2` bước UTXO và tối đa `30` nút quanh giao dịch trung tâm.
4. **Định hướng Phase 2**:
   - Xây dựng tập dữ liệu huấn luyện có nhãn xác thực dựa trên các **Observable Blockchain Features** và đặc trưng cấu trúc đồ thị UTXO thực tế (có thể tái tạo 100% từ dữ liệu on-chain).
   - Huấn luyện, hiệu chuẩn xác suất và kiểm định độc lập theo thời gian mô hình GNN/Tabular mới dành riêng cho dữ liệu Bitcoin thực tế trước khi bật tính năng chấm điểm rủi ro trên giao diện.
