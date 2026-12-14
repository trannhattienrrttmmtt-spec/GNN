# Báo Cáo Kiểm Toán Bộ Dữ Liệu Phase 3A (`dataset_audit_report.md`)

- **Thời điểm kiểm toán (UTC)**: `2026-12-04T10:19:48.769825+00:00`
- **Phiên bản Dataset gốc kiểm toán**: `bitcoin-mainnet-utxo-gad-v2.0` (`bitcoin_mainnet_gad_v2.0`)
- **Kết luận kiểm toán kỹ thuật**: **`PASS 100% TOÀN VẸN KỸ THUẬT — CẦN MỞ RỘNG ĐA NGÀY Ở PHASE 3B TRƯỚC KHI ĐÁNH GIÁ MÔ HÌNH`**

---

## 1. Xác Minh Toàn Vẹn Tệp, Khóa Duy Nhất & SQLite (`6/6` SHA256 PASS)

- Toàn bộ `6/6` tệp xuất trong `data/bitcoin_live/processed/` (`transactions.parquet`, `features.parquet`, `edges.parquet`, `node_mapping.parquet`, `feature_schema.json`, `data_quality_report.md`) khớp tuyệt đối mã băm SHA256 và dung lượng byte.
- **Trùng lặp TXID**: `0` bản ghi trùng trong cả Parquet (`18.224` nút duy nhất) và SQLite (`18.273` nút duy nhất; `0` lỗi khóa ngoại).
- **Ánh xạ `node_id`**: Song ánh liên tục `0 .. 18.223` khớp chính xác thứ tự dòng giữa `transactions.parquet` và `node_mapping.parquet`.
- **Tách biệt Mempool**: `25` giao dịch `mempool_first_seen` chưa xác nhận trong SQLite đã được loại trừ hoàn toàn khỏi bộ dữ liệu xuất `confirmed_block`.

---

## 2. Giải Trình Chính Xác Mẫu Số `9.999` Giao Dịch Thường & Phân Loại Node

Kiểm toán chi tiết từng nhóm nút trong bộ dữ liệu Phase 2 (`18.224` nút tổng cộng):

| Nhóm Node (`cohort_role` / `record_completeness`) | Tổng số nút | Giao dịch thường (`is_coinbase=0`) | Coinbase (`is_coinbase=1`) | Có trong `features.parquet`? | Đủ 27/27 đặc trưng? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`target` (`full`)** | **`10.000`** | **`9.997`** | **`3`** | Có (`10.000` dòng) | `9.997 / 9.997` (`100%`); `3` coinbase khuyết 8 trường đầu vào/phí |
| **`context_only` (`full`)** | **`2`** | **`2`** | `0` | Có (`2` dòng) | `2 / 2` (`100%`) |
| **`context_only` (`stub_reference`)** | **`8.222`** | Chưa tải chi tiết (`NaN`) | Chưa tải (`NaN`) | **Không (`0` dòng)** | **Không (`0/27` quan sát được)** |
| **Tổng cộng (`confirmed_block`)** | **`18.224`** | **`9.999` (trong `full`)** | **`3`** | **`10.002` dòng** | **`9.999` dòng đủ 27/27** |

> **Xác minh mẫu số `9.999`**: Con số `9.999` giao dịch `non-coinbase` trong báo cáo Phase 2 là tổng của **`9.997` giao dịch `target` không phải coinbase** + **`2` giao dịch `context_only` đầy đủ** ở cuối trang phân trang cuối của Block `#978,725` (`9.997 + 2 = 9.999`, cộng `3` coinbase = `10.002` dòng trong `features.parquet`). Trong Phase 3–4, chúng ta tách rạch ròi **`target_non_coinbase_mask`** khỏi `context_only` và khỏi `coinbase`, đồng thời **không bao giờ coi `stub_reference` là nút có đủ 27 đặc trưng hay tính hàm mất mát tái tạo trên chúng**.

---

## 3. Kiểm Tra Giá Trị Khuyết, Vô Cực (`±inf`), Thứ Tự Trong Block & Đa Cạnh UTXO

1. **Giá trị vô cực (`±inf`)**: **`0`** trên toàn bộ `27` cột đặc trưng cũng như mọi cột số của `transactions.parquet` và `edges.parquet`.
2. **Giá trị khuyết (`NaN`)**: **`0`** trên toàn bộ giao dịch thường (`is_coinbase == 0`). Riêng `3` giao dịch `coinbase` đều nằm ở vị trí `tx_index_in_block == 0` của mỗi khối và để `NaN` đúng 8 đặc trưng đầu vào/phí (`fee_sats`, `fee_rate_sat_vb`, `total_input_sats`, `avg/std/max/min_input_sats`, `fee_to_input_ratio`).
3. **Đa đồ thị UTXO (`Multigraph`) vs Ma trận kề khử trùng (`Deduplicated PyG Adjacency`)**:
   - Tổng số cạnh tiêu thụ outpoint UTXO (`edges.parquet`): **`18.830` cạnh** (`11.576` cạnh `stub -> full`, `1.010` cạnh liên khối `full -> full`, `6.244` cạnh nội khối `full -> full`).
   - Số cặp giao dịch có hướng duy nhất `(source_txid -> target_txid)`: **`16.174` cặp** (có **`784` cặp** tiêu thụ từ `2` đến `49` UTXO song song giữa cùng hai giao dịch).
4. **Tính nhân quả tuyệt đối trong cùng một Block (`Intra-Block Causal Ordering`)**:
   - Trên toàn bộ **`6.244 / 6.244` cạnh nội khối (`100,00%`)**, chỉ số thứ tự trong khối luôn thỏa mãn nghiêm ngặt **`source.tx_index_in_block < target.tx_index_in_block`** (`0` vi phạm, `0` cạnh tự nối, `0` cạnh ngược chiều cao khối). Điều này cho phép truyền tin nhân quả `previous_tx -> spending_tx` ngay cả đối với chuỗi chi tiêu nối tiếp (CPFP) bên trong cùng một khối mà **không hề rò rỉ tương lai**!
5. **So sánh độ liên thông khi có `stub_reference` vs chỉ giữ `full` nodes**:
   - Đồ thị có `stub_reference` (`18.224` nút, `16.174` cặp cạnh): `2.493` thành phần liên thông yếu (`WCC`), cụm lớn nhất `2.853` nút.
   - Đồ thị chỉ giữ `full` nodes (`10.002` nút, `6.993` cặp cạnh): `4.576` `WCC`, cụm lớn nhất `2.189` nút, và **`4.060` nút trở thành cô lập** (do cha UTXO nằm ở các khối trước `#978,723`).

---

## 4. Lý Do Phải Thực Hiện Phase 3B (Mở Rộng Dữ Liệu Đa Ngày)

Bộ dữ liệu Pilot Phase 2 chỉ trải trên `3` khối liên tiếp (`#978,723 → #978,725`), tương ứng khoảng thời gian **`921` giây (`~15,35` phút)** trong cùng một buổi sáng. Khoảng thời gian 15 phút hoàn toàn chưa phản ánh sự biến thiên phí mạng lưới, mật độ mempool và hành vi giao dịch giữa các ngày khác nhau trong tuần. Do đó, **Phase 3B** tiến hành mở rộng lên **`>= 50.000` giao dịch mục tiêu đã xác nhận** trải rộng trên các cửa sổ khối liên tiếp cách đều nhiều ngày trước khi thực hiện EDA, chia tập theo thời gian và huấn luyện mô hình.
