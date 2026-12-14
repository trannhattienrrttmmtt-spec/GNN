# Hướng Dẫn Sử Dụng Hệ Thống Elliptic-GNN & Real Bitcoin Intelligence (`USER_GUIDE.md`)

## 1. Hai Nhánh Mô Hình Độc Lập
1. **Elliptic Research (Học có giám sát — Supervised Classification)**: Phân loại giao dịch `Illicit / Licit` trên tập dữ liệu Elliptic (203.769 nút, 165 đặc trưng NoTS ẩn danh). Mô hình chính thức là **Tri-Fusion RF + XGBoost + BiDir-GraphSAGE** (`Validation F1 = 98.48% ± 0.06%`, `Historical Test F1 = 81.49% ± 0.92%`), đối sánh với **RF + BiDir-GraphSAGE** (`Historical Test F1 = 82.35% ± 0.38%`).
2. **Real Bitcoin Intelligence (Phát hiện bất thường không giám sát — Unsupervised Graph Anomaly Detection)**: Chấm điểm độ hiếm kỹ thuật/cấu trúc UTXO trên dữ liệu Bitcoin Mainnet tự thu thập (`63.832` giao dịch xác nhận, `26` đặc trưng hoạt động) bằng **Causal GraphSAGE Autoencoder**, **Isolation Forest** và **MLP Autoencoder**. **Lưu ý**: Phân vị bất thường (`Validation Percentile`) **không phải** xác suất rửa tiền (`AML probability`) và không gán nhãn `Illicit/Licit`.

## 2. Cách Khởi Động Giao Diện Web
```powershell
cd C:\Users\Admin\Elliptic-GNN
python -m streamlit run app.py
```

## 3. Hướng Dẫn Nhập Mã Giao Dịch & Đọc Kết Quả
- **Nhập Elliptic ID**: Mở trang **Phát hiện & Mạng lưới** hoặc **Mạng lưới Blockchain Elliptic**, nhập mã số nguyên (ví dụ `355163044`, `355213280`, `232431890`), chọn mô hình đóng băng (mặc định `Tri-Fusion`) và bấm **Chạy Inference Thật**.
- **Nhập Bitcoin TXID Mainnet**: Mở trang **Bitcoin thực tế** (xem thông tin chuỗi) hoặc **Phát hiện bất thường Bitcoin** (chấm điểm bất thường), dán chuỗi **64 ký tự hex** hợp lệ. Giao dịch chưa xác nhận (`unconfirmed`) sẽ hiển thị thông báo chờ xác nhận thay vì chấm điểm sai chế độ.
- **Cách đọc Anomaly Percentile**: Phân vị được hiệu chuẩn duy nhất trên tập Validation lịch sử (`P95 = Elevated anomaly`, `P99 = High anomaly`, `P99.5 = Very high anomaly`).
- **Cách xem XAI**:
  - Trên **Elliptic XAI**: xem phân rã `0.30·RF + 0.50·XGB + 0.20·SAGE`, TreeSHAP nhánh bảng, BiDir-GraphSAGE Feature IG và **Directional Edge IG** (chính thức).
  - Trên **Bitcoin XAI**: xem phân rã phần dư tái tạo 26 chiều (tổng `100%`), Integrated Gradients FixedRef, Causal Edge IG (phân biệt cha `full` và `stub_reference`) và Isolation Forest PermutationSHAP.
- **Cách xem Cảnh báo**: Mở trang **Cảnh báo bất thường Bitcoin**, lọc theo mức độ (`Elevated / High / Very high`), tìm theo TXID, ghi chú `Acknowledge` (chỉ xác nhận đã rà soát kỹ thuật) hoặc chuyển thẳng sang trang Bitcoin XAI.
