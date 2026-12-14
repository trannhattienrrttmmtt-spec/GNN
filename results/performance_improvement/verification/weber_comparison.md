# Đối Chiếu Khoa Học Với Weber et al. (2019) (`weber_comparison.md`)

- **Bài báo gốc đối chiếu**: Mark Weber, Giacomo Domeniconi, Jie Chen, Daniel Karl I. Weidele, Claudio Bellei, Tom Robinson, Charles E. Leiserson (2019), *"Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics"*, KDD '19 Workshop on Anomaly Detection in Finance (`arXiv:1908.02591`).
- **Tình trạng nguồn gốc tài liệu**: Repository `C:\Users\Admin\Elliptic-GNN` không lưu trữ bản PDF gốc hay mã nguồn gốc của Weber et al. (2019) (chỉ có chú thích tham chiếu kiến trúc tại `models.py` dòng 29). Các thông số giao thức và con số chuẩn dưới đây được đối chiếu từ thông tin xuất bản công khai của `arXiv:1908.02591` (Table 1) và kiểm chứng trực tiếp trên bộ dữ liệu Elliptic gốc trong `data/`.

---

## 1. Bảng Đối Chiếu Giao Thức Thực Nghiệm (Protocol Comparison)

| Tiêu chí kỹ thuật | Weber et al. (2019) (`arXiv:1908.02591`) | Dự án `Elliptic-GNN` (Stage 1–5) | Mức độ tương đương |
| :--- | :--- | :--- | :---: |
| **Bộ dữ liệu gốc** | Elliptic Bitcoin (`203.769` nút, `234.355` cạnh có hướng, `49` time steps) | Chính xác cùng bộ CSV gốc (`203.769` nút, `234.355` cạnh, `49` time steps) | **Giống hệt 100%** |
| **Tập kiểm thử (`Test`)** | `time_step 35–49` (`15` bước; `16.670` nút có nhãn: `1.083` Illicit, `15.587` Licit) | `time_step 35–49` (`15` bước; `16.670` nút có nhãn: `1.083` Illicit, `15.587` Licit) | **Giống hệt 100%** |
| **Tập huấn luyện (`Train`)** | **`time_step 1–34`** (`34` bước; `29.894` nút có nhãn: `3.462` Illicit, `26.432` Licit — chia `70:30`) | **`time_step 1–30`** (`30` bước; `26.905` nút có nhãn: `2.954` Illicit, `23.951` Licit) | **KHÁC BIỆT (`30` vs `34` bước)** |
| **Tập thẩm định (`Validation`)** | Không tách riêng `31–34` khỏi tập huấn luyện cuối cùng | Tách riêng **`time_step 31–34`** (`4` bước; `2.989` nút có nhãn: `508` Illicit, `2.481` Licit) | **KHÁC BIỆT** |
| **Chế độ đặc trưng (`Feature Mode`)** | `AF` đầy đủ **`166` đặc trưng** (`time_step` cột 0 + `93` Local + `72` Aggregated 1-hop) | Nguồn từ `AF`, nhưng bản Improved loại bỏ cột 0 (`time_step`) -> **`165` đặc trưng (`NoTS`)** + nén mượt ngoại lai `5·arcsinh(z/5)` cho GNN | **KHÁC BIỆT (Tiền xử lý)** |
| **Hướng truyền tin đồ thị** | Đồ thị có hướng 1 chiều (`src -> dst`) cho 2-layer GCN / Skip-GCN | Truyền tin **2 chiều tách trọng số riêng** (`conv_fwd` trên `edge_index` + `conv_rev` trên `flip(edge_index)`) trong cùng snapshot | **KHÁC BIỆT (Kiến trúc)** |
| **Cơ chế kết hợp RF + GNN** | Early/Feature Fusion (`RF_AF+NE`): ghép vector nhúng GCN vào `166` đặc trưng rồi huấn luyện `RandomForest(n_estimators=50, max_features=50)` | Late Probability Fusion: tổ hợp lồi xác suất `(1 - α)·P_RF + α·P_GNN` (hoặc Simplex 3 mô hình), chọn `α` và ngưỡng `p*` trên `Val 31–34` | **KHÁC BIỆT (Phương pháp)** |
| **Ngưỡng phân loại (`Threshold`)** | Mặc định (`0.50` trên xác suất RF / argmax softmax GNN) | Tối ưu ngưỡng `p*` trên `Validation 31–34` theo lưới `0.10..0.88` (bước `0.02`) | **KHÁC BIỆT** |
| **Lớp dương (`Positive Class`)** | `Illicit` (`class '1'`) | `Illicit` (`class '1' -> label 1`) | **Giống hệt 100%** |
| **Định nghĩa chỉ số `Illicit F1`** | $F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ trên `16.670` nút Test có nhãn | Chính xác cùng công thức `f1_score(..., pos_label=1)` trên `16.670` nút Test có nhãn | **Giống hệt 100%** |
| **Số lượng Seeds báo cáo** | Báo cáo điểm đơn lẻ (không công bố độ lệch chuẩn 5 seeds cụ thể trong Table 1) | Trung bình ± Độ lệch chuẩn mẫu (`ddof=1`) qua **5 seeds cố định** (`42, 100, 777, 999, 2024`) | **Nghiêm ngặt hơn** |

---

## 2. Đối Chiếu Định Lượng Các Mốc Kết Quả Trên `Test (time_step 35–49)`

| Mô hình | Nguồn / Giao thức Train | Test Precision | Test Recall | Test Illicit F1 (`35–49`) | Ghi chú kiểm định |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **GCN (`AF`)** | Weber et al. 2019 (`Train 1–34`) | `~0.812` | `~0.512` | `0.628` | Tham chiếu bài báo gốc |
| **Skip-GCN (`AF`)** | Weber et al. 2019 (`Train 1–34`) | `~0.812` | `~0.623` | `0.705` | Tham chiếu bài báo gốc (có thêm 4 bước `31–34` trong Train) |
| **Random Forest (`AF`)** | Weber et al. 2019 (`Train 1–34`) | `~0.956` | `~0.670` | **`0.788`** | Mốc baseline cây quyết định kinh điển |
| **Random Forest (`AF + GCN NE`)** | Weber et al. 2019 (`Train 1–34`) | `~0.971` | `~0.675` | **`0.796`** | Mốc kết hợp RF + Graph Embeddings của Weber |
| --- | --- | :---: | :---: | :---: | :--- |
| **`01_RF_W3_Baseline` (`Seed 42`)** | Nội bộ (`Train 1–30`, `Val 31–34`) | `0.8678` | `0.7211` | `0.7877` | Xấp xỉ sát mốc `0.788` của Weber nhưng nhạy theo seed |
| **`01_RF_W3_Baseline` (`5 seeds`)** | Nội bộ (`Train 1–30`, `Val 31–34`) | `0.8412 ± 0.0198` | `0.7245 ± 0.0021` | `0.7784 ± 0.0080` | Baseline nội bộ chuẩn xác nhất để so sánh cùng giao thức |
| **`Late Fusion RF + GAT` cũ (`5 seeds`)** | Nội bộ (`Train 1–30`, `Val 31–34`) | `0.8884 ± 0.0580` | `0.7230 ± 0.0050` | `0.7964 ± 0.0227` | Tương đương mức `0.796` của Weber nhưng phương sai lớn |
| **`12_TriFusion_RF_XGB_SAGE` (`5 seeds`)** | **Chọn chính thức bởi Val (`Train 1–30`)** | `0.9290 ± 0.0278` | `0.7261 ± 0.0042` | **`0.8149 ± 0.0092`** | **+0.0366** vs RF nội bộ 5 seeds; **+0.0189** vs Weber `0.796` |
| **`08_Fusion_RF_GraphSAGE_Improved` (`5 seeds`)** | **Test-best post-hoc (`Train 1–30`)** | `0.9721 ± 0.0110` | `0.7145 ± 0.0098` | **`0.8235 ± 0.0038`** | **+0.0452** vs RF nội bộ 5 seeds; **+0.0275** vs Weber `0.796` |

---

## 3. Đánh Giá Tính Hợp Lệ Khi So Sánh & Giới Hạn Tuyên Bố Khoa Học

1. **KHÔNG được tuyên bố "cùng một giao thức huấn luyện 100%" với Weber et al. (2019)**:
   - Mô hình của chúng tôi chỉ được học nhãn giám sát tới **`time_step 30`** (`26.905` nút — ít hơn Weber **4 bước thời gian gần Test nhất** tức ít hơn `2.989` nút có nhãn bao gồm `508` giao dịch Illicit ở `31–34`), đổi lại chúng tôi sử dụng `31–34` để chọn trọng số pha trộn `α` và ngưỡng quyết định `p*`.
   - Việc huấn luyện chỉ tới bước `30` thực chất **khắt khe hơn về khoảng cách thời gian (temporal horizon)** khi dự đoán `35–49` (đặc biệt giải thích vì sao GNN thuần khi chỉ học tới bước `30` đạt `0.569–0.596`, thấp hơn Skip-GCN học sát tới bước `34` của Weber `0.705`), trong khi việc tinh chỉnh ngưỡng và kết hợp xác suất trên `31–34` lại giúp hệ thống Fusion đạt Recall cao hơn (`0.715–0.726` so với `~0.675` của Weber) ở cùng mức Precision rất cao (`0.929–0.972`).
2. **So sánh hợp lệ nhất là so sánh nội bộ cùng giao thức (`Internal Same-Split Controlled Comparison`)**:
   - Đặt cạnh `01_RF_W3_Baseline` (`0.7784 ± 0.0080`), `03_RF_Tuned` (`0.7873 ± 0.0167`) và `Late Fusion RF + GAT` cũ (`0.7964 ± 0.0227`) trên **chính xác cùng split `1–30 / 31–34 / 35–49` và cùng 5 seeds**, cả `12_TriFusion_RF_XGB_SAGE` (`0.8149 ± 0.0092`) lẫn `08_Fusion_RF_GraphSAGE_Improved` (`0.8235 ± 0.0038`) đều chứng minh sự cải thiện thực chất và nhất quán trên cả 5/5 seeds.
3. **KHÔNG được tuyên bố "State-of-the-Art (SOTA)" chỉ dựa trên việc vượt Weber et al. (2019)**:
   - Bài báo của Weber et al. (2019) là bài báo giới thiệu tập dữ liệu (benchmark paper) từ năm 2019. Từ 2020 đến nay đã có nhiều công trình chuyên sâu trên Elliptic (như *EvolveGCN* — Pareja et al., AAAI 2020; các mô hình subgraph/self-supervised GNN và continual AML năm 2021–2025) sử dụng nhiều biến thể giao thức khác nhau. Trong đồ án, chỉ nên trình bày kết quả này như **"cải tiến có kiểm soát vượt mốc tham chiếu kinh điển của Weber et al. (2019) trên cùng tập Test `35–49` dù sử dụng ít bước thời gian huấn luyện hơn (`1–30` so với `1–34`)"**.
