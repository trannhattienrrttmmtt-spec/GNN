# HƯỚNG DẪN DEMO HỆ THỐNG BLOCKGUARD AI TRƯỚC HỘI ĐỒNG

**Hệ thống**: BlockGuard AI — Blockchain Intelligence Platform  
**Mã nguồn**: `C:\Users\Admin\Elliptic-GNN`  
**Thời lượng demo đề xuất**: 10–12 phút

---

## 0. Nguyên tắc cốt lõi cần nêu rõ với Hội đồng

Hệ thống gồm **hai nhánh AI hoàn toàn độc lập**, tuyệt đối không trộn dữ liệu, không trộn nhãn và không dùng mô hình nhánh này cho nhánh kia:

1. **Nhánh A — Elliptic Research (Supervised Transaction Classification)**:
   - Dataset Elliptic (203.769 giao dịch, 165 đặc trưng ẩn danh NoTS, chia thời gian chặt Train 1–30 / Val 31–34 / Test 35–49).
   - Mô hình chính thức được chọn theo Validation F1: **Tri-Fusion (`0.30 × RF + 0.50 × XGB + 0.20 × BiDir-GraphSAGE`, ngưỡng `0.42`)** — Val F1 `98.48% ± 0.06%`, Historical Test F1 `81.49% ± 0.92%`.
   - Mô hình đối sánh: **RF + BiDir-GraphSAGE** — Historical Test F1 `82.35% ± 0.38%`.
2. **Nhánh B — Real Bitcoin Intelligence (Unsupervised Graph Anomaly Detection)**:
   - Tự thu thập dữ liệu thật từ Bitcoin Mainnet qua Mempool.space / Blockstream.info (tập huấn luyện cố định `bitcoin-mainnet-utxo-gad-v3.0-multiday`: 63.832 giao dịch, 26 đặc trưng quan sát được).
   - Mô hình chính: **Causal GraphSAGE Autoencoder** (kèm đối sánh Isolation Forest & MLP Autoencoder).
   - **Lưu ý quan trọng**: Phân vị bất thường (`Validation Percentile`) đo **độ hiếm kỹ thuật/cấu trúc UTXO** so với phân phối Validation v3.0 — **không phải xác suất rửa tiền (`AML probability`)** và không gắn nhãn `Illicit`/`Licit` cho giao dịch Bitcoin Mainnet.

---

## 1. Kịch bản Demo 13 bước chi tiết

### Bước 1 — Khởi chạy BlockGuard AI
Mở PowerShell tại `C:\Users\Admin\Elliptic-GNN` và chạy:
```powershell
python -m streamlit run app.py --server.port 8501
```
Mở trình duyệt tại `http://localhost:8501`.

### Bước 2 — Giới thiệu trang `Tổng quan`
- Trình bày 5 thẻ KPI trực tiếp đọc từ SQLite Monitoring DB (tách biệt với tập huấn luyện 63.832 giao dịch).
- Chuyển đổi bộ lọc thời gian **`1 giờ` / `24 giờ` / `7 ngày`** và chỉ ra:
  - Biểu đồ trái: số giao dịch mới thu thập & mới phân tích theo từng chu kỳ (**UTC+7 — `Asia/Ho_Chi_Minh`**), tự động tách 2 trục Y nếu hai đại lượng chênh lệch tỉ lệ lớn.
  - Biểu đồ phải: phân phối mức bất thường sắp xếp từ thấp đến cao (`Dưới ngưỡng` → `Bất thường` → `Bất thường cao` → `Bất thường rất cao`).
  - Bảng dưới cùng: tối đa 5 cảnh báo mới nhất với màu nhất quán với biểu đồ và nút **`Xem tất cả →`**.

### Bước 3 — Phân tích giao dịch Elliptic bằng `Tri-Fusion`
- Chọn mục **`Phân tích giao dịch`** trên sidebar → chuyển radio sang **`Elliptic Research`**.
- Nhập mã giao dịch mẫu Validation: `355163044` (hoặc nút Unknown `232431890` để minh họa không gán nhãn Unknown thành Licit).
- Giữ mô hình mặc định **`Tri-Fusion (Official: RF + XGB + BiDir-GraphSAGE)`** và bấm **`Phân tích`**.
- Chỉ ra 4 thẻ KPI: xác suất Illicit, dự đoán theo ngưỡng Validation `0.42`, phân rã 3 thành phần (`RF / XGB / BiDir-GraphSAGE`) và đồ thị lân cận 2-hop.

### Bước 4 — Xem `TreeSHAP` và `Directional Edge IG` (Phase 5 XAI)
- Bấm nút **`Tạo giải thích Phase 5 XAI (TreeSHAP + Directional Edge IG)`**.
- Giải thích hai đơn vị tách biệt (không trộn SHAP và IG):
  - **Weighted Tabular SHAP (`80%`)**: đóng góp của RF + XGBoost trên 165 đặc trưng ẩn danh.
  - **BiDir-GraphSAGE Feature IG (`20%`)**: đóng góp đặc trưng qua mạng nơ-ron đồ thị hai chiều.
- Mở expander **`Thông tin kỹ thuật & Directional Edge IG`**: trình bày đóng góp từng cạnh có hướng (`ig_fwd`, `ig_rev`) — nhấn mạnh cạnh ngược `rev` là chiều truyền tin của lớp `conv_rev`, không phải giao dịch Bitcoin ngược chiều.

### Bước 5 — Phân tích một Bitcoin TXID thực tế trên Mainnet
- Chuyển radio trên cùng về **`Bitcoin Mainnet`** (giao diện cô lập hoàn toàn, không còn input Elliptic/Tri-Fusion).
- Chọn nhanh một nút **`Mẫu #1`** hoặc dán bất kỳ TXID Bitcoin Mainnet 64 ký tự hex đã xác nhận → bấm **`Phân tích`**.

### Bước 6 — Xem Anomaly Score và Validation Percentile
- Trình bày 4 thẻ KPI: `Anomaly Score` (Causal GraphSAGE AE), `Validation Percentile` (độ hiếm kỹ thuật), `Mức cảnh báo` theo ngưỡng đóng băng (`P95`, `P99`, `P99.5`) và `Trạng thái giao dịch` (`Đã xác nhận` + số Block).

### Bước 7 — Xem đồ thị UTXO nhân quả 2-hop
- Chỉ ra đồ thị UTXO 2D có hướng: nút mục tiêu (xanh dương), cha 1-hop đầy đủ `Full` (xanh lá), cha 1-hop `Stub` (xám) và các cạnh nhân quả được tô nổi theo **Causal Edge IG**.
- Có thể mở thêm mục **`Mạng lưới giao dịch`** để xem đồ thị cỡ lớn hơn.

### Bước 8 — Xem giải thích XAI trực tuyến cho Bitcoin Mainnet
- Trình bày phần tóm tắt tiếng Việt, biểu đồ **Top 5 đóng góp phần dư tái tạo (`%`)** và **Top 5 Integrated Gradients FixedRef** (bấm checkbox để mở rộng đủ 26 đặc trưng nếu hội đồng yêu cầu).

### Bước 9 — Bật `Live Monitoring`
- Mở mục **`Giám sát trực tiếp`** (hoặc bấm trực tiếp **`Bắt đầu giám sát`** ở trang `Tổng quan`).
- Bấm **`Bắt đầu giám sát`** → chỉ ra tiến trình nền Windows độc lập (PID thật, nhịp tim `heartbeat`, trạng thái chuyển sang **`Đang hoạt động`**).
- Bật công tắc **`Tự động cập nhật (10s)`** để minh họa cơ chế `@st.fragment` chỉ làm mới cục bộ khu vực giám sát mà không tải lại toàn ứng dụng.

### Bước 10 — Theo dõi giao dịch mới
- Chỉ ra 5 thẻ KPI (`Đã thu thập`, `Đã xác nhận`, `Đã phân tích`, `Đang chờ xử lý`, `Cảnh báo`), 3 biểu đồ thời gian thực (UTC+7) và bảng giao dịch giám sát gần nhất tự động cập nhật.
- Có thể minh họa nút **`Tạm dừng`** → **`Tiếp tục`** để chứng minh điều khiển IPC thật.

### Bước 11 — Mở cảnh báo đã phát sinh thực tế
- Mở mục **`Cảnh báo`**, lọc theo mức **`Bất thường cao`** hoặc **`Bất thường rất cao`**.
- Chọn một cảnh báo thực tế → bấm **`Xem XAI cho giao dịch này`**: hệ thống tự động chuyển về `Phân tích giao dịch` (chế độ `Bitcoin Mainnet`) và giải thích **chính xác ngữ cảnh SQLite lúc chấm điểm** (sai số điểm giữa bảng dự đoán và XAI `< 1e-6`).
- Minh họa nút **`Xác nhận rà soát`** (lưu `ACKNOWLEDGED` vào SQLite).

### Bước 12 — Trình bày kết quả nghiên cứu và Ablation Study
- Mở mục **`Nghiên cứu mô hình`**:
  - `Kết quả chính`: biểu đồ 5-seed Historical Test (`Tri-Fusion 81.49%`, `RF + BiDir-GraphSAGE 82.35%`).
  - `So sánh bài báo`: đối chiếu Weber et al. (2019) kèm ghi chú khác biệt giao thức split.
  - `Ablation Study`: chứng minh vai trò của truyền tin hai chiều (`BiDir`) và GNN Error Correction.
  - `XAI Evaluation`: Directional Edge IG đạt `2.58×` so với random (vượt GNNExplainer `0.43×`).
  - `Thí nghiệm cũ`: lưu trữ tách biệt RF+GAT Week 3–6, không trộn vào kết quả chính.

### Bước 13 — Dừng Monitoring an toàn
- Quay lại **`Giám sát trực tiếp`** → bấm **`Dừng`** → xác nhận trạng thái chuyển về **`Đã dừng`** (tiến trình nền thoát sạch, SQLite checkpoint được lưu an toàn).

---

## 2. Giới hạn cần minh bạch khi Hội đồng hỏi
1. **Dữ liệu Bitcoin Mainnet không có nhãn AML**: Hệ thống nhánh Bitcoin là Unsupervised Anomaly Detection; mọi cảnh báo là **độ bất thường kỹ thuật/cấu trúc**, cần chuyên viên rà soát chứ không kết luận phạm pháp.
2. **Phụ thuộc API công cộng (`mempool.space` / `blockstream.info`)**: Tốc độ thu thập mempool và truy vấn cha 1-hop bị giới hạn bởi rate limit công cộng (`0.25–0.35s/req`), không quét toàn bộ 100% mempool toàn cầu.
3. **Training-serving context skew trên phiên ngắn**: Khi mới chạy giám sát ngắn hạn, nhiều giao dịch cha 1-hop nằm ở các block cũ trước phiên giám sát sẽ ở dạng `stub_reference`, làm phân phối điểm bất thường hơi cao hơn mức tham chiếu Validation P95 (5%).
4. **Hạ tầng đơn máy (SQLite WAL + RTX 3050 4GB)**: Phù hợp quy mô đồ án và giám sát nghiên cứu liên tục; triển khai cấp doanh nghiệp sẽ cần Bitcoin Core full node nội bộ và cơ sở dữ liệu phân tán.
