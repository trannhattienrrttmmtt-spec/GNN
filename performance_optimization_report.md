# PHASE 6.2 — STREAMLIT PERFORMANCE & NAVIGATION OPTIMIZATION REPORT

**Dự án**: `C:\Users\Admin\Elliptic-GNN` (`BlockGuard AI`)  
**Phiên bản Streamlit**: `1.50.0` (hỗ trợ đầy đủ `@st.fragment(run_every=...)`, `st.cache_resource`, `st.cache_data`, `st.form`)  
**Trạng thái**: **HOÀN TẤT & ĐÃ KIỂM CHỨNG**

---

## 1. Nguyên Nhân Thực Tế Gây Lỗi Chậm, Mờ Giao Diện & Lệch Trang/Chế Độ

Quá trình profiling thực tế trên `app.py` và toàn bộ `web/*.py` trước khi tối ưu đã xác định chính xác **9 nguyên nhân gốc**:

1. **Tải sớm (eager load) tập dữ liệu Elliptic 203.769 nút ngay trong `app.py`**:
   - Trước tối ưu, `app.py` gọi `_load_elliptic_cached()` ngay khi mở `Phân tích giao dịch` và `Mạng lưới giao dịch`, bất kể chế độ mặc định là **Bitcoin Mainnet** (`+7,477.9 ms`, `+440 MB RAM`).
2. **Tải trùng tập dữ liệu Elliptic 2 lần (Duplicate Dataset Load)**:
   - `app.py` tải Elliptic qua `web/data_service.py::load_dataset()`, đồng thời `web/elliptic_phase6_service.py::load_elliptic_phase6_runtime()` gọi `load_elliptic_data()` thêm lần thứ 2 độc lập.
3. **Trang `Cài đặt` tải toàn bộ 6 mô hình + 203.769 nút Elliptic (`51,445.5 ms`!)**:
   - `render_settings_page()` gọi trực tiếp `load_elliptic_phase6_runtime()` và `get_cached_btc_scorer()` chỉ để hiển thị 6 thẻ trạng thái, khiến mở trang `Cài đặt` treo **51,4 giây** và tăng thêm **+303 MB RAM**.
4. **Auto-inference & Auto-XAI ngay khi chuyển sang chế độ `Elliptic Research`**:
   - Dòng `if do_run or "bg_ell_last_bundle" not in st.session_state:` trong `web/ui_pages_core.py` lập tức chạy `load_elliptic_phase6_runtime()` + `run_elliptic_live_inference()` + `generate_on_demand_elliptic_xai()` trước khi người dùng bấm nút **Phân tích**, đồng thời khởi tạo mới 2 `shap.TreeExplainer` mỗi lần tính XAI.
5. **Nguyên nhân Sidebar hiển thị `Giám sát trực tiếp` nhưng nội dung vẫn là `Phân tích giao dịch` & chế độ `Bitcoin Mainnet` vẫn hiện input Elliptic/Tri-Fusion**:
   - Khi rerun bị chặn 15–51 giây bởi các nguyên nhân (1)–(4), giao diện Streamlit làm mờ (dim/blur) toàn bộ DOM cũ của `Phân tích giao dịch` / `Elliptic Research` trong khi radio sidebar hoặc radio chế độ đã đổi sang lựa chọn mới.
   - Ngoài ra, nút nhảy từ `Cảnh báo` sang `Phân tích giao dịch` chỉ gán `bg_nav_target` mà **không đặt lại `tx_analysis_mode_radio = "Bitcoin Mainnet"`** trước khi khởi tạo widget, nên nếu trước đó người dùng đang ở `Elliptic Research`, trang vẫn mở nhầm giao diện Elliptic.
   - Hai chế độ Bitcoin và Elliptic không nằm trong container riêng biệt (`st.container(key=...)`) và không có bước đồng bộ hóa trạng thái trước khi tạo widget.
6. **Import nặng ở top-level (`app.py`, `ui_pages_core.py`, `ui_pages_research.py`, `bitcoin_phase6_pages.py`)**:
   - Import sớm `bitcoin_monitor.service` (kéo theo `torch`, `torch_geometric`, `sklearn`), `shap`, `xgboost`, `networkx`, `streamlit_xai_backend` ngay khi khởi động trang `Tổng quan` khiến cold-start mất **18,649.0 ms** và tiêu tốn **587.5 MB RAM**.
7. **Trang `Nghiên cứu mô hình` thực thi đồng thời cả 5 tab trên mỗi rerun (`682.4 ms` warm)**:
   - `st.tabs` luôn chạy toàn bộ code của cả 5 tab dù 4 tab đang ẩn; tab `Thí nghiệm cũ` gọi `load_full_dataset_xai_index()` không cache; `load_phase5_elliptic_xai_tables()` đọc 4 file `.parquet` nặng dù trang chỉ cần 2 file CSV fidelity nhỏ.
8. **Thiếu `@st.fragment` trên `Giám sát trực tiếp`**:
   - Mỗi lần bấm `Refresh` hoặc đổi trạng thái monitoring phải rerun toàn bộ ứng dụng thay vì chỉ cập nhật cục bộ khu vực giám sát.
9. **Thiếu `st.form` cho ô nhập TXID & tham số phân tích**:
   - Nhập liệu hoặc đổi tham số trong `Phân tích giao dịch` / `Mạng lưới giao dịch` kích hoạt rerun ngay lập tức trước khi người dùng bấm nút xác nhận.

---

## 2. Các File Đã Sửa & Kiến Trúc Tối Ưu Đã Triển Khai

| File | Thay đổi chính |
| :--- | :--- |
| [app.py](file:///C:/Users/Admin/Elliptic-GNN/app.py) | Xóa toàn bộ import nặng ở top-level; xóa `_load_elliptic_cached()` khỏi router; áp dụng nguồn trạng thái navigation duy nhất (`bg_active_page`) đồng bộ với `blockguard_nav_radio` **trước** khi khởi tạo widget qua `_sync_navigation_before_widgets()` và `on_change`; lazy-import đúng module trang đang mở. |
| [web/data_service.py](file:///C:/Users/Admin/Elliptic-GNN/web/data_service.py) | Hợp nhất một điểm tải duy nhất `@st.cache_resource` `get_cached_elliptic_dataset()` chia sẻ giữa mọi trang/service; thêm bộ đếm telemetry thread-safe (`get_runtime_load_counters()`) và `@st.cache_data` cho `load_comparison_results()`. |
| [web/elliptic_phase6_service.py](file:///C:/Users/Admin/Elliptic-GNN/web/elliptic_phase6_service.py) | Chuyển sang lazy imports (`torch`, `torch_geometric`, `shap`, `joblib`); dùng chung `get_cached_elliptic_dataset()` (xóa duplicate load); phân biệt cache key theo `(device_key, bundle_version, seed)`; cache `shap.TreeExplainer` bằng `@st.cache_resource` (`get_cached_elliptic_shap_explainers()`); bọc inference/XAI trong `threading.Lock` (`_ELLIPTIC_INFERENCE_LOCK`); thêm `get_elliptic_frozen_integrity_summary()` (`@st.cache_data(ttl=300)`) và `load_phase5_elliptic_fidelity_csvs()`. |
| [web/bitcoin_phase6_pages.py](file:///C:/Users/Admin/Elliptic-GNN/web/bitcoin_phase6_pages.py) | Chuyển sang lazy imports (`torch`, `bitcoin_anomaly`, `phase5_xai`, `bitcoin_monitor.service`); phân biệt `@st.cache_resource` theo `(bundle_id, seed, device_key)`; thêm `BTC_INFERENCE_LOCK` và `get_btc_frozen_integrity_summary()` (`@st.cache_data(ttl=300)`). |
| [web/ui_pages_core.py](file:///C:/Users/Admin/Elliptic-GNN/web/ui_pages_core.py) | Lazy-import `bitcoin_monitor.service`, `networkx`, `elliptic_phase6_service`, `bitcoin_phase6_pages`; tách biệt hoàn toàn chế độ `Bitcoin Mainnet` và `Elliptic Research` trong container & namespace key riêng (`bg_mode_btc_container` / `bg_mode_ell_container`, `bg_btc_*` / `bg_ell_*`); bọc input vào `st.form` (`bg_btc_analysis_form`, `bg_ell_analysis_form`); tắt auto-inference Elliptic và tính Phase 5 XAI hoàn toàn theo yêu cầu; triển khai `@st.fragment(run_every="10s")` + `st.rerun(scope="fragment")` cho `Giám sát trực tiếp` (tự dừng khi rời trang); đồng bộ `bg_pending_tx_mode = "Bitcoin Mainnet"` khi nhảy từ `Cảnh báo`. |
| [web/ui_pages_research.py](file:///C:/Users/Admin/Elliptic-GNN/web/ui_pages_research.py) | Lazy-import toàn bộ thư viện ML; bọc `Mạng lưới giao dịch` trong `st.form` và chỉ tải Elliptic khi người dùng thực sự chọn & bấm hiển thị; đổi `Nghiên cứu mô hình` sang điều hướng mục lazy (chỉ thực thi 1/5 mục đang mở, chỉ đọc 2 CSV fidelity, cache `load_full_dataset_xai_index` trong `st.cache_resource` khi tra cứu Legacy); đổi `Cài đặt` sang kiểm tra SHA256 nhẹ trên đĩa mà không ép tải 203k dòng + 6 mô hình. |
| [tests/test_phase62_performance_and_navigation.py](file:///C:/Users/Admin/Elliptic-GNN/tests/test_phase62_performance_and_navigation.py) | Bộ kiểm thử tự động mới cho 5 vòng chuyển đổi 7 trang, độ trễ warm `<500ms`, `0` API request khi chuyển trang, cô lập chế độ Bitcoin/Elliptic, cache hit, thread safety, tương đương dự đoán (`<5e-6`) và XAI additivity. |

---

## 3. Benchmark Trước / Sau Tối Ưu

Nguồn dữ liệu đo thực tế: [baseline_perf_before.json](file:///C:/Users/Admin/Elliptic-GNN/results/final_ui_redesign/baseline_perf_before.json) và [perf_after_optimization.json](file:///C:/Users/Admin/Elliptic-GNN/results/final_ui_redesign/perf_after_optimization.json).

### 3.1. Độ trễ Cold-Start & Warm-Navigation (5 vòng đầy đủ qua cả 7 trang)

| Trang / Tác vụ | Cold Trước (ms) | Cold Sau (ms) | Cải thiện Cold | Warm Trước (ms) | Warm Sau TB 5 vòng (ms) | Mục tiêu `<500ms` |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: |
| `Tổng quan` (khởi động đầu) | 18,649.0 | **1,784.0** | **10.5× nhanh hơn** | 93.5 | **120.0** | PASS |
| `Phân tích giao dịch` (mặc định BTC) | 7,477.9 | **5,365.5** *(chỉ lần đầu import module)* | **1.4× nhanh hơn** | 15.6 | **15.8** | PASS |
| `Giám sát trực tiếp` | 152.5 | **168.5** | Tương đương | 155.7 | **145.9** | PASS |
| `Cảnh báo` | 20.8 | **17.7** | **1.2× nhanh hơn** | 18.3 | **20.3** | PASS |
| `Mạng lưới giao dịch` | 9.4 | **14.1** | Tương đương | 12.9 | **13.4** | PASS |
| `Nghiên cứu mô hình` | 1,786.0 | **642.6** | **2.8× nhanh hơn** | 682.4 | **15.9** | **PASS (42.9× nhanh hơn)** |
| `Cài đặt` | 51,445.5 | **54.3** | **947.4× nhanh hơn** | 52.3 | **47.0** | PASS |
| Chuyển chế độ `Bitcoin → Elliptic` | >51,000 *(auto-run)* | **15.7** | **>3,200× nhanh hơn** | — | **15.7** | PASS |
| Chuyển chế độ `Elliptic → Bitcoin` | *(treo/lệch DOM)* | **15.5** | Sạch & tức thì | — | **15.5** | PASS |

### 3.2. Tài nguyên, Cache & Tính nhất quán

| Chỉ số kiểm chứng | Trước tối ưu | Sau tối ưu | Kết quả |
| :--- | :---: | :---: | :---: |
| Số lần tải tập Elliptic 203k khi duyệt 7 trang × 5 vòng | **2 lần** (trùng lặp) | **0 lần** (chỉ tải 1 lần duy nhất khi chạy Elliptic) | PASS |
| Số lần tải checkpoint mô hình khi duyệt 7 trang × 5 vòng | **6 mô hình** (Elliptic + BTC) | **0 lần** (lazy on-demand) | PASS |
| Số API request ngoài khi duyệt 7 trang × 5 vòng | 0 | **0** | PASS |
| RAM (RSS) sau khi duyệt toàn bộ 7 trang | **1,537.2 MB** | **562.5 MB** (**−974.7 MB / −63.4%**) | PASS |
| Đồng bộ Sidebar ↔ Nội dung (`bg_active_page`) | Có lệch khi rerun chậm | **35/35 lượt khớp 100%** | PASS |
| Cô lập chế độ Bitcoin Mainnet ↔ Elliptic Research | Lẫn input Elliptic/Tri-Fusion | **Cô lập 100%** | PASS |
| Prediction Equivalence (`live_vs_saved_abs_diff`, TX `355163044`) | `< 5e-6` | **`< 5e-6` (không đổi)** | PASS |
| XAI Consistency (`rf_additivity_err` / `xgb_additivity_err`) | `< 1e-10` / `< 1e-6` | **`< 1e-10` / `< 1e-6` (cache hit = `True`)** | PASS |
| Thread safety (`ThreadPoolExecutor` 3 luồng đồng thời) | Chưa khóa | **PASS (`_ELLIPTIC_INFERENCE_LOCK`, `BTC_INFERENCE_LOCK`)** | PASS |

---

## 4. Kết Quả Kiểm Thử Hồi Quy (Regression Tests)

- `tests/test_phase62_performance_and_navigation.py` (**3/3 PASS**):
  - `test_01_five_round_seven_page_navigation_consistency_and_latency`: PASS (`0` exceptions, `0` API calls, warm avg `<150 ms` trên cả 7 trang).
  - `test_02_bitcoin_elliptic_mode_isolation_and_no_auto_inference`: PASS.
  - `test_03_single_cache_load_equivalence_xai_and_thread_safety`: PASS (dataset chỉ tải đúng `1` lần duy nhất).
- `tests/test_phase6_web_and_monitoring.py` (**5/5 PASS**):
  - Toàn bộ kiểm thử inference đóng băng Elliptic, SQLite monitoring queue/reorg/alerts, subprocess IPC lifecycle (`Start/Pause/Resume/Stop`), render 7 trang, và regression guard cho Bug F & Bug H đều PASS.
- **Bảo toàn tuyệt đối**: Không huấn luyện lại mô hình, không thay đổi weights/scalers/thresholds (`55/55` Elliptic SHA256 và `6/6` Bitcoin SHA256 giữ nguyên), không xóa chức năng, không tạo dữ liệu giả.
