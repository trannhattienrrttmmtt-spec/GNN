# Báo Cáo Tổng Kết Phase 3 — Kiểm Toán, Mở Rộng Đa Ngày, Chia Tập Thời Gian & Đồ Thị UTXO Nhân Quả (`phase3_report.md`)

- **Phiên bản Dataset mới**: `bitcoin-mainnet-utxo-gad-v3.0-multiday` *(bảo toàn nguyên vẹn 100% dataset Phase 2 `bitcoin-mainnet-utxo-gad-v2.0`)*
- **Khoảng thời gian thực tế**: **`12.111` ngày** qua `16` khối Bitcoin Mainnet đã xác nhận sâu.

## 1. Bảng Phân Chia Theo Thời Gian Nguyên Khối (`Phase 3D` — `0` Khối Bị Cắt Đôi)

| Tập dữ liệu | Số khối nguyên vẹn | Danh sách Block Heights | Tổng Target TXs | Target Non-Coinbase | Tỷ lệ thực tế | Khoảng thời gian (UTC) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`Train`** | `11` | `[976995, 976996, 977283, 977284, 977285, 977571, 977572, 977859, 977860, 978147, 978148]` | **`44,102`** | **`44,091`** | **`69.09%`** | `2026-11-22T04:41Z` → `2026-11-30T03:37Z` |
| **`Validation`** | `2` | `[978435, 978436]` | **`9,730`** | **`9,728`** | **`15.24%`** | `2026-12-02T05:16Z` → `2026-12-02T05:25Z` |
| **`Test`** | `3` | `[978723, 978724, 978725]` | **`10,000`** | **`9,997`** | **`15.67%`** | `2026-12-04T07:06Z` → `2026-12-04T07:22Z` |

## 2. Tiền Xử Lý Chống Lệch Phân Phối Chỉ Fit Trên Train (`Phase 3E`)

- **Tách riêng `coinbase`**: `16` giao dịch phát hành khối mới được tách vào `coinbase_mask` riêng, không trộn vào tập huấn luyện giao dịch tiêu thụ UTXO và không gán giá trị `0` giả cho phí/đầu vào.
- **Biến đổi đặc trưng (`26` đặc trưng hoạt động)**:
  - `22` đặc trưng số lượng/giá trị không âm lệch mạnh được biến đổi `log1p(x)` → chuẩn hóa trung vị/IQR (`RobustCenter/IQR`) → nén mượt ngoại lai `10 * arcsinh(z / 10)` → chuẩn hóa phương sai đơn vị (`StandardScaler`), **fit hoàn toàn trên `44,091` giao dịch `Train`**.
  - Lưu mặt nạ khả dụng `obs_mask` tường minh; không coi `Train` là tập dữ liệu sạch tuyệt đối không có bất thường.

## 3. Đồ Thị PyG UTXO Nhân Quả Nghiêm Ngặt (`Phase 3F`)

- **Chiều truyền tin duy nhất**: `previous_transaction -> spending_transaction` (`0` cạnh đảo chiều từ tương lai về quá khứ; `0` vi phạm thứ tự khối hoặc thứ tự `tx_index_in_block` trong cùng khối).
- **Chính sách `stub_reference`**: `53,536` nút cha ngoài cửa sổ khối mang cờ `is_full_observed = 0.0` và `obs_mask = 0.0` trên cả 26 đặc trưng — không bao giờ tính hàm mất mát tái tạo trên `stub_reference`.
- **Trạng thái kiểm định**: **ĐẠT 100% YÊU CẦU ĐỂ CHUYỂN SANG PHASE 4**.
