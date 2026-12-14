# Hướng Dẫn Vận Hành Dịch Vụ Giám Sát Bitcoin Trực Tiếp (`MONITORING_GUIDE.md`)

## 1. Kiến Trúc Service Độc Lập
Dịch vụ giám sát (`bitcoin_monitor/`) chạy trên tiến trình riêng biệt, hoàn toàn tách khỏi vòng lặp render của Streamlit:
`Collector (Mempool + Confirmed Blocks) -> SQLite (WAL) -> Inference Queue -> Frozen Scoring Worker -> Alert Engine -> Streamlit Dashboard`.

## 2. Lệnh CLI Chính Thức
```powershell
cd C:\Users\Admin\Elliptic-GNN
python run_bitcoin_monitor.py start --poll-interval 12 --confirmation-depth 1
python run_bitcoin_monitor.py status
python run_bitcoin_monitor.py pause
python run_bitcoin_monitor.py resume
python run_bitcoin_monitor.py stop
```
Chế độ chạy thử giới hạn (`smoke-test`):
```powershell
python run_bitcoin_monitor.py start --smoke-test --max-cycles 1 --max-block-pages 1
```

## 3. Điều Khiển Trên Web, Kiểm Tra Database & Xử Lý Lỗi API
- **Trên Web**: Mở trang **Giám sát Bitcoin trực tiếp** để dùng các nút thật **Start / Pause / Resume / Stop / Refresh**.
- **Kiểm tra Database**: Dữ liệu giám sát lưu tại `data/bitcoin_live/bitcoin_transactions.sqlite3` ở chế độ `WAL` (không sửa đổi tập huấn luyện `results/real_bitcoin_anomaly/datasets/v3_multiday/`).
- **Xử lý lỗi API (HTTP 429 / Timeout)**: Hệ thống tự động tuân thủ `Retry-After` và backoff (không đổi provider để né HTTP 429), ghi lỗi vào bảng `collection_errors` và `system_events` mà không làm sập worker.
- **Dừng an toàn**: Luôn dùng nút **Stop Monitoring** hoặc `python run_bitcoin_monitor.py stop` để worker đóng kết nối SQLite/HTTP và lưu checkpoint sạch.
