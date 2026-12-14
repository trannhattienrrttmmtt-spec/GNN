# REAL BITCOIN MVP — Hướng Dẫn Sử Dụng Chế Độ Phân Tích Bitcoin Thực Tế (Phase 1)

Tài liệu này mô tả chức năng **Bitcoin Thực Tế (`Live Bitcoin Explorer`)** thuộc **Phase 1: Data Ingestion + UTXO Visualization** trong ứng dụng Streamlit `Elliptic-GNN`.

---

## 1. Cách Chạy Ứng Dụng

Tại thư mục gốc `C:\Users\Admin\Elliptic-GNN`:

```powershell
streamlit run app.py
```

Sau khi giao diện mở trên trình duyệt:
- Chọn **`₿  Bitcoin thực tế`** ở thanh điều hướng bên trái (Sidebar) hoặc bấm nút **`₿ 5. Bitcoin Thực Tế`** trên thanh điều hướng nhanh đầu trang.
- Các trang nghiên cứu hiện có (**Tổng quan**, **Phát hiện & Mạng lưới**, **Phân tích mô hình**, **Trí tuệ nhân tạo giải thích được**) vẫn giữ nguyên 100%.

---

## 2. Cách Nhập TXID & Tra Cứu

1. Nhập một **Bitcoin Transaction Hash (TXID)** trên mạng **Bitcoin Mainnet** gồm **đúng 64 ký tự thập lục phân (`0-9`, `a-f`)** vào ô tìm kiếm tại **Section A**, hoặc bấm chọn nhanh một trong các giao dịch lịch sử có sẵn:
   - `f4184fc596403b9d638783cf57adfe4c75c605f6356fbc91338530e9831e9e16` *(Giao dịch P2P đầu tiên ở Block #170)*
   - `cca7507897abc89628f450e8b1e0c6fca4ec3f7b34cccf55f3f531c659ff4d79` *(Giao dịch Bitcoin Pizza 10.000 BTC ở Block #57043)*
   - `b1fea52486ce0c62bb442b530a3f0132b826c74e473d1f2c220bfa78111c5082` *(Giao dịch Coinbase phát hành khối ở Block #170)*
2. Tuỳ chỉnh **Độ sâu đồ thị UTXO (`1` hoặc `2` hop)** và **Giới hạn số nút tối đa (`5` → `30` nút)**.
3. Nhấn **`Tra cứu giao dịch`**.

> **Lưu ý quan trọng**: Không nhập mã số nguyên nội bộ của bộ dữ liệu Elliptic (ví dụ `70023047`) vào trang này. Hai chế độ dữ liệu được tách biệt hoàn toàn.

---

## 3. Nguồn Dữ Liệu API & Bảo Mật

- **API chính**: `https://mempool.space/api`
- **API dự phòng tự động**: `https://blockstream.info/api`
- **Các endpoint sử dụng**:
  - `GET /tx/{txid}`
  - `GET /tx/{txid}/status`
  - `GET /tx/{txid}/outspends`
- **Bảo vệ an toàn**:
  - Chỉ kết nối HTTPS tới allowlist cố định; không nhận URL hoặc hostname từ người dùng.
  - Có timeout, giới hạn tốc độ gọi API, retry hữu hạn kèm exponential backoff cho lỗi tạm thời (`429`, `5xx`, lỗi mạng) và cache theo trạng thái xác nhận (`TTL = 3600s` cho giao dịch đã xác nhận, `TTL = 45s` cho giao dịch mempool chưa xác nhận).

---

## 4. Các Đặc Trưng Đã Trích Xuất & Giới Hạn Hiện Tại

### Đặc trưng quan sát được (Observable Features — Section E)
Hệ thống tính toán chính xác trên số nguyên `satoshis` (`1 BTC = 100.000.000 sats`):
`number_of_inputs`, `number_of_outputs`, `fee_sats`, `fee_rate_sat_vb`, `total_input_sats`, `total_output_sats`, `transaction_size`, `transaction_weight`, `is_coinbase`, `is_confirmed`, `has_segwit_witness`, `known_previous_transactions_count`, `known_spending_transactions_count`, `observed_graph_in_degree`, `observed_graph_out_degree`.

### Giới hạn dữ liệu & Phạm vi Phase 1
- **Chưa dự đoán AML (`Illicit`/`Licit`)**: Mô hình Elliptic-GNN hiện tại yêu cầu 166 đặc trưng ẩn danh độc quyền của Elliptic nên chưa áp dụng lên giao dịch Bitcoin Mainnet thô (hiển thị rõ tại **Section F**).
- **Liên kết đồ thị thuần UTXO**: Đồ thị tại **Section D** chỉ vẽ mũi tên có hướng `A → B` khi có bằng chứng trực tiếp giao dịch `B` tiêu thụ đầu ra UTXO của `A`; không suy diễn chủ sở hữu chung qua địa chỉ và hiển thị cảnh báo rõ ràng khi đồ thị bị giới hạn bởi số nút tối đa hoặc API.
- **Không tự tách tiền thừa (Change Output)**: Tổng giá trị đầu ra phản ánh tổng mọi UTXO được tạo mới trong giao dịch, không khẳng định toàn bộ số BTC đó được chuyển cho một người nhận bên ngoài.

---

## 5. Kiểm Thử

Chạy bộ unit test offline (không cần kết nối mạng):
```powershell
python -m unittest -v tests.test_bitcoin_api_client tests.test_bitcoin_transaction_parser tests.test_bitcoin_graph_builder tests.test_bitcoin_feature_extractor tests.test_bitcoin_live_streamlit
```
- **Kết quả đã kiểm chứng**: `23/23 PASS`.

Chạy kiểm thử kết nối mạng thực tế (Live Smoke Test có giới hạn request):
```powershell
python results\real_bitcoin_mvp\run_live_smoke_test.py
```
- **Kết quả đã kiểm chứng**: `PASS` (cả `mempool.space` và `blockstream.info` đều phản hồi chính xác giao dịch Block `#170`).
