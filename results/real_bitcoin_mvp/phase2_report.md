# Báo Cáo Tổng Kết Phase A & Phase B (`phase2_report.md`)
## Kiểm Chứng Cuối Cùng Nghiên Cứu Elliptic & Hệ Thống Thu Thập Dữ Liệu Bitcoin Mainnet Thực Tế

- **Dự án**: `Elliptic-GNN` (`C:\Users\Admin\Elliptic-GNN`)
- **Thời điểm xuất báo cáo (UTC)**: `2026-12-04T08:23:23.997782+00:00`
- **Báo cáo kiểm chứng Phase A**: [final_verification_report.md](file:///C:/Users/Admin/Elliptic-GNN/results/final_model/reports/final_verification_report.md) · [final_verification_summary.json](file:///C:/Users/Admin/Elliptic-GNN/results/final_model/reports/final_verification_summary.json)
- **Cơ sở dữ liệu Bitcoin Mainnet**: [bitcoin_transactions.sqlite3](file:///C:/Users/Admin/Elliptic-GNN/data/bitcoin_live/bitcoin_transactions.sqlite3) (`42.42 MiB` / `44,478,464` bytes)
- **Bộ dữ liệu Parquet đã xuất (`pyarrow`)**: [dataset_manifest.json](file:///C:/Users/Admin/Elliptic-GNN/data/bitcoin_live/processed/dataset_manifest.json) · [data_quality_report.md](file:///C:/Users/Admin/Elliptic-GNN/data/bitcoin_live/processed/data_quality_report.md) · [feature_schema.json](file:///C:/Users/Admin/Elliptic-GNN/data/bitcoin_live/processed/feature_schema.json)

---

## Phần I — Kết Quả Kiểm Chứng Cuối Cùng Nghiên Cứu Elliptic (Phase A)

1. **Đối chiếu số liệu từng seed (`ddof=1`)**: Toàn bộ tệp CSV trong `results/final_ablation/` khớp tuyệt đối (`< 1e-12`) với kết quả tính trực tiếp từ xác suất từng seed (`42, 100, 777, 999, 2024`). Các sai lệch chép tay trong `final_ablation_report.md` (`A3 Val PR-AUC = 0.8857 ± 0.0112`, `A4 Val PR-AUC = 0.9099 ± 0.0177`, `A8 Test Precision = 0.8941 ± 0.0291`, `A8 Test PR-AUC = 0.7941 ± 0.0035`, số `FP` của `A3`/`A4` = `268.4` / `305.8`) và diễn đạt khoa học (Mục A3) đã được tái sinh tự động và đính chính triệt để.
2. **Toàn vẹn Model Bundles**: Đã nạp lại và xác minh `55/55` mã băm SHA256 cho cả mô hình chính thức **`final-tri_fusion-5seeds-8c6b4a519c6a`** (`Val F1 = 0.9848 ± 0.0006`, `Test F1 = 0.8149 ± 0.0092`) và mô hình đối sánh **`final-rf_bidir_sage-5seeds-161bc1e2349f`** (`Test F1 = 0.8235 ± 0.0038`), xác nhận `0` nhãn dự đoán sai khác trên cả Validation (`2.989` nút) và Historical Test (`16.670` nút), đồng thời bảo toàn nguyên vẹn `week5-xai-af-seed42-26c2e41d0968` và toàn bộ dữ liệu SHAP/GNNExplainer Tuần 5–6.

---

## Phần II — Kiến Trúc Hệ Thống Thu Thập Dữ Liệu Bitcoin Mainnet Thực Tế (Phase B)

| Thành phần | Đường dẫn | Chức năng chính |
| :--- | :--- | :--- |
| **Config & HTTP Client** | [config.py](file:///C:/Users/Admin/Elliptic-GNN/bitcoin_data/config.py) | Allowlist HTTPS (`mempool.space` chính, `blockstream.info` dự phòng lỗi 5xx/mạng), giới hạn tốc độ, ngân sách request, tôn trọng `Retry-After` (tuyệt đối không đổi provider để né HTTP 429) |
| **SQLite Layer (9 bảng)** | [database.py](file:///C:/Users/Admin/Elliptic-GNN/bitcoin_data/database.py) | Quản lý WAL SQLite với câu lệnh tham số hóa `?`, lưu số nguyên `satoshis`, tách biệt `target`/`context_only`, `confirmed`/`unconfirmed`/`reorg_orphaned`, không lưu thông tin định danh cá nhân hay nhãn giả |
| **Historical Collector** | [historical_collector.py](file:///C:/Users/Admin/Elliptic-GNN/bitcoin_data/historical_collector.py) | Phân trang 25 giao dịch/request qua `/block/:hash/txs/:start_index`, chọn block liên tiếp độ sâu xác nhận `>= 6`, commit nguyên tử theo trang, hỗ trợ `Ctrl+C` & `--resume` có kiểm tra reorg |
| **Live Mempool Collector** | [live_collector.py](file:///C:/Users/Admin/Elliptic-GNN/bitcoin_data/live_collector.py) | Polling có giới hạn `/mempool/recent` + `/tx/:txid`, khử trùng lặp TXID, ghi nhận `first_observed_mempool_unix` và log khoảng trống thu thập (`COLLECTION_GAP`) |
| **Confirmation Tracker** | [confirmation_tracker.py](file:///C:/Users/Admin/Elliptic-GNN/bitcoin_data/confirmation_tracker.py) | Theo dõi chuyển trạng thái `unconfirmed -> confirmed` và phát hiện `chain reorganization` mà không làm bẩn snapshot `mempool_first_seen` đã khóa |
| **Leak-Free Feature Pipeline** | [feature_pipeline.py](file:///C:/Users/Admin/Elliptic-GNN/bitcoin_data/feature_pipeline.py) | Trích xuất `27` đặc trưng on-chain & UTXO ngược dòng tại đúng `prediction_cutoff`, tách biệt `confirmed_block` và `mempool_first_seen`, giữ nguyên `None`/`NaN` |
| **UTXO Graph Builder** | [graph_dataset_builder.py](file:///C:/Users/Admin/Elliptic-GNN/bitcoin_data/graph_dataset_builder.py) | Dựng đồ thị có hướng `previous_tx -> spending_tx` kèm chứng cứ `(source_vout, target_vin, value_sats)`, lọc chặt theo `cutoff` và kiểm toán chống rò rỉ tương lai |
| **Parquet Dataset Exporter** | [dataset_exporter.py](file:///C:/Users/Admin/Elliptic-GNN/bitcoin_data/dataset_exporter.py) | Xuất `transactions.parquet`, `features.parquet`, `edges.parquet`, `node_mapping.parquet`, `feature_schema.json`, `dataset_manifest.json`, `data_quality_report.md` |
| **CLI Entrypoint** | [collect_bitcoin_data.py](file:///C:/Users/Admin/Elliptic-GNN/collect_bitcoin_data.py) | Cung cấp 5 lệnh thực tế đã kiểm thử: `historical`, `live`, `status`, `export`, `verify` |
| **Web Monitoring Page** | [bitcoin_monitor_page.py](file:///C:/Users/Admin/Elliptic-GNN/web/bitcoin_monitor_page.py) | Trang Streamlit **`📡  Giám sát Bitcoin trực tiếp`** đọc chỉ-đọc từ SQLite, không chạy ngầm collector trong vòng lặp render, không hiện điểm bất thường hay nhãn giả |

### Các Khối Đã Xác Nhận Thu Thập Thực Tế Từ Bitcoin Mainnet
| Block Height | Block Hash | Tổng TX trong Block | Thời gian Khối (UTC) | Kích thước |
| :---: | :--- | :---: | :---: | :---: |
| `#978,723` | `000000000000000000004efe2f416dac1d22bc8b534d915d13c153e9d307afea` | `4,779` | `2026-12-04 07:06:40 UTC` | `1,625,789` B |
| `#978,724` | `0000000000000000000092681262a5510304074a5e59164b5006224200d2bc91` | `4,323` | `2026-12-04 07:18:49 UTC` | `1,655,865` B |
| `#978,725` | `0000000000000000000013130a40a391d3a2a5ee2b4d567fbc4b8b025a6ffd64` | `5,087` | `2026-12-04 07:22:01 UTC` | `1,761,537` B |

### Mẫu 5 Giao Dịch Live Mempool Mới Thu Thập Thực Tế (`source_mode = 'live_mempool'`)
| TXID | Phí (`sats`) | `vsize` (`vB`) | `Inputs / Outputs` | Tổng Output (`sats`) | Quan sát tại Provider (UTC) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `3ec948b335b178987bcb7a6708ba6162e76618fa226489ef4c75e3ca8b861667` | `1325` | `326` | `1` / `3` | `7,515,287` | `2026-12-04T08:13:43Z` |
| `3a3e217ca4d9d651d795208c1fe6fcd7ecce450936584eb270159e4ba2bcac76` | `169` | `141` | `1` / `2` | `1,125,167,862` | `2026-12-04T08:13:42Z` |
| `9ee5d1065c09769e54cf32ba0b33a9020be748cf1ce3d2362038482611938ef7` | `296` | `161` | `1` / `2` | `22,534` | `2026-12-04T08:13:42Z` |
| `19f0cb26372651d43dfd69fc473dc427a47fb68773ba676f81b37cf00c2f5740` | `252` | `210` | `2` / `2` | `767,168,539` | `2026-12-04T08:13:42Z` |
| `197209b9a10baee65368813e68050b9e926270d5e34a2fcb709be7f46c424195` | `170` | `142` | `1` / `2` | `2,452,738` | `2026-12-04T08:13:42Z` |

---

## Phần III — Giải Đáp Trực Tiếp 16 Câu Hỏi Bắt Buộc (Mục B17)

1. **Final model bundles đã được xác minh chưa?**
   - **Đã xác minh 100%**: Cả hai gói `final-tri_fusion-5seeds-8c6b4a519c6a` (chính thức) và `final-rf_bidir_sage-5seeds-161bc1e2349f` (đối sánh) đã được kiểm tra `55/55` mã băm SHA256, nạp lại toàn bộ `StandardScaler`, `RF_Tuned`, `XGB_Tuned`, `BiDir-GraphSAGE` qua đủ 5 seeds (`42, 100, 777, 999, 2024`), đối chiếu khớp xác suất và `0` nhãn phân loại lệch. Gói `week5-xai-af-seed42-26c2e41d0968` và dữ liệu XAI Tuần 5–6 được bảo toàn nguyên vẹn.
2. **Sai lệch số liệu Ablation đã sửa chưa?**
   - **Đã sửa triệt để**: Bảng tổng hợp trong [final_ablation_report.md](file:///C:/Users/Admin/Elliptic-GNN/results/final_ablation/final_ablation_report.md) đã được tái sinh tự động từ kết quả từng seed (`ddof=1`): `A3 Val PR-AUC = 0.8857 ± 0.0112`, `A4 Val PR-AUC = 0.9099 ± 0.0177`, `A8 Test Precision = 0.8941 ± 0.0291`, `A8 Test PR-AUC = 0.7941 ± 0.0035`, số `FP` trung bình của `A3`/`A4` (`268.4` / `305.8`), và đính chính diễn đạt khoa học ở Mục 2 & Mục 8.
3. **Tổng số tests PASS/FAIL?**
   - **`97/97 PASS`, `0 FAIL`, `0 ERROR`** trên toàn bộ `19` module kiểm thử tự động (`unittest discover -s tests -p "test_*.py"`), cộng thêm bài kiểm thử trực tuyến `run_live_smoke_test.py` và `collect_bitcoin_data.py verify` đều **`PASS`**.
4. **Đã thu thập được bao nhiêu giao dịch Bitcoin thật?**
   - **`10.027` giao dịch Bitcoin Mainnet đầy đủ** (`record_completeness = 'full'`), bao gồm chính xác **`10.000` giao dịch mục tiêu đã xác nhận (`confirmed target`)**, **`2` giao dịch `context_only` đầy đủ** ở cuối trang phân trang cuối, và **`25` giao dịch mới từ live mempool (`unconfirmed target`)**, cùng với **`8.246` nút tham chiếu UTXO cha (`stub_reference`)** $\rightarrow$ tổng cộng **`18.273` nút giao dịch duy nhất** trong SQLite.
5. **Dữ liệu lấy từ block nào?**
   - Từ **3 khối liên tiếp đã xác nhận sâu (`>= 6` confirmations)** trên Bitcoin Mainnet: **Block `#978,723`**, **Block `#978,724`** và **Block `#978,725`**.
6. **Có lấy được giao dịch mempool mới không?**
   - **Có**: Đã thu thập thực tế **`25` giao dịch chưa xác nhận** từ mempool của `mempool.space` kèm dấu thời gian quan sát `first_observed_mempool_unix` (ghi rõ là thời điểm nhà cung cấp quan sát, không đồng nhất với thời điểm phát tán toàn cầu) và trích xuất `25` bản ghi `mempool_first_seen` độc lập.
7. **Database ở đâu?**
   - Tại [data/bitcoin_live/bitcoin_transactions.sqlite3](file:///C:/Users/Admin/Elliptic-GNN/data/bitcoin_live/bitcoin_transactions.sqlite3) (dung lượng `44.478.464` bytes $\approx$ `42,42 MiB`, đầy đủ 9 bảng chuẩn hóa).
8. **Có bao nhiêu features?**
   - **`27` đặc trưng kỹ thuật & cấu trúc UTXO ngược dòng có thể tái tạo** (`bitcoin_mainnet_gad_v2.0`), được định nghĩa đầy đủ tên, công thức, đơn vị, chính sách khuyết và tính khả dụng tại `prediction_cutoff` trong [feature_schema.json](file:///C:/Users/Admin/Elliptic-GNN/data/bitcoin_live/processed/feature_schema.json).
9. **Có bao nhiêu target nodes và context nodes?**
   - Trong bộ dữ liệu xuất chuẩn `confirmed_block` (`data/bitcoin_live/processed/`): **`10.000` target nodes** và **`8.224` context nodes** (`2` giao dịch đầy đủ + `8.222` nút tham chiếu UTXO cha; tổng cộng `18.224` nút đồ thị). Trong toàn bộ SQLite (tính cả phiên live mempool): **`10.025` target nodes** và **`8.248` context nodes** (`18.273` nút).
10. **Có bao nhiêu graph edges?**
    - **`18.830` cạnh tiêu thụ UTXO có hướng (`previous_tx -> spending_tx`)** trong `edges.parquet` (trong đó có **`7.254` cạnh nội bộ `Full -> Full` chiếm `38,52%`** chỉ trong 3 khối liên tiếp!), và **`18.861` cạnh** trong toàn bộ SQLite (`7.259` cạnh nội bộ). Không có bất kỳ cạnh giả nào tạo từ việc trùng địa chỉ.
11. **Feature completeness?**
    - **`100,00%`** trên toàn bộ giao dịch thường (`non-coinbase`): `9.999 / 9.999` giao dịch thường ở chế độ `confirmed_block` và `25 / 25` giao dịch ở chế độ `mempool_first_seen` đều có đủ `27/27` đặc trưng hợp lệ.
12. **Có thiếu dữ liệu không?**
    - **Không có giao dịch thường nào bị thiếu `prevout`, phí, kích thước hay trọng lượng (`full_tx_with_missing_data = 0`)**. Chỉ có đúng **`3` giao dịch `coinbase`** (1 giao dịch đầu mỗi khối `#978,723..#978,725`) để `NaN` có chủ đích tại 8 đặc trưng giá trị đầu vào & phí theo chính sách chuẩn (không ép thành `0`), và `8.222` giao dịch cha nằm ở các khối cũ hơn được lưu dạng `stub_reference` có giới hạn để tôn trọng ngân sách API công cộng.
13. **Temporal leakage checks?**
    - **Đạt `100%` (`4/4` kiểm toán SQLite + kiểm thử đơn vị tự động)**: `0` cạnh tương lai từ khối lớn hơn sang khối nhỏ hơn, `0` dấu thời gian mempool giả trên giao dịch lịch sử, `0` rò rỉ `block_height` vào snapshot `mempool_first_seen`, và `0` đặc trưng tương lai (`future out-degree`, `spending tx`, `confirmation latency`).
14. **Checkpoint/resume có hoạt động không?**
    - **Hoạt động chính xác**: Đã kiểm chứng thực tế ngay trên Bitcoin Mainnet khi thu thập thí điểm `100` giao dịch ở Block `#978,723`, dừng lại kiểm định, sau đó chạy `--resume` tiếp tục chính xác từ `next_start_index = 100` lên đủ `10.000` giao dịch mục tiêu mà không trùng lặp hay bỏ sót trang nào, đồng thời có kiểm tra `block_hash` chống chain reorganization.
15. **Dataset đã sẵn sàng cho Unsupervised Graph Anomaly Detection chưa?**
    - **Đã sẵn sàng 100%**: Bộ dữ liệu trong `data/bitcoin_live/processed/` gồm đầy đủ `transactions.parquet`, `features.parquet`, `edges.parquet`, `node_mapping.parquet`, `feature_schema.json`, `dataset_manifest.json` (có SHA256 từng tệp) và `data_quality_report.md`, hoàn toàn sạch rò rỉ thời gian và không chứa nhãn giả.
16. **Lệnh thực tế để tiếp tục thu thập dữ liệu?**
    ```powershell
    # Mở rộng thu thập tiếp các khối đã xác nhận (ví dụ lên 20.000 target transactions):
    python collect_bitcoin_data.py historical --target 20000 --resume --max-requests 2500 --rate-interval 0.25

    # Thu thập thêm giao dịch mới từ live mempool có giới hạn an toàn:
    python collect_bitcoin_data.py live --max-txs 100 --max-runtime 180 --poll-interval 5.0 --resume

    # Kiểm tra tiến độ, xuất lại Parquet và xác minh toàn vẹn bất kỳ lúc nào:
    python collect_bitcoin_data.py status
    python collect_bitcoin_data.py export --mode confirmed_block
    python collect_bitcoin_data.py verify
    ```
