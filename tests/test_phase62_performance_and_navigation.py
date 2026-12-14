# -*- coding: utf-8 -*-
"""Phase 6.2 — Performance, Caching, Lazy Loading, Navigation & Mode Isolation Test Suite."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

import requests
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web.data_service import get_runtime_load_counters
from web.elliptic_phase6_service import (
    ELLIPTIC_MODEL_CHOICES,
    generate_on_demand_elliptic_xai,
    load_elliptic_phase6_runtime,
    run_elliptic_live_inference,
)


class TestPhase62PerformanceAndNavigation(unittest.TestCase):
    def test_01_five_round_seven_page_navigation_consistency_and_latency(self) -> None:
        """Switch across all 7 pages 5 times: verify 0 exceptions, 0 API calls, nav sync, and <500ms warm latency."""
        pages = [
            ("◫  Tổng quan", "Tổng quan"),
            ("⌕  Phân tích giao dịch", "Phân tích giao dịch"),
            ("◉  Giám sát trực tiếp", "Giám sát trực tiếp"),
            ("△  Cảnh báo", "Cảnh báo"),
            ("☍  Mạng lưới giao dịch", "Mạng lưới giao dịch"),
            ("▤  Nghiên cứu mô hình", "Nghiên cứu mô hình"),
            ("⚙  Cài đặt", "Cài đặt"),
        ]
        api_calls = {"count": 0}
        orig_get = requests.Session.get

        def _spy_get(sess, *args, **kwargs):
            api_calls["count"] += 1
            return orig_get(sess, *args, **kwargs)

        with patch.object(requests.Session, "get", _spy_get):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run(timeout=180)
            self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
            self.assertEqual(at.session_state["bg_active_page"], "Tổng quan")

            # Warm-up pass across all 7 pages
            for lbl, canonical in pages[1:]:
                at.sidebar.radio[0].set_value(lbl).run(timeout=180)
                self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
                self.assertEqual(at.session_state["bg_active_page"], canonical)

            # 5 full warm rounds
            warm_ms = {lbl: [] for lbl, _ in pages}
            for _ in range(5):
                for lbl, canonical in pages:
                    t0 = time.perf_counter()
                    at.sidebar.radio[0].set_value(lbl).run(timeout=180)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    warm_ms[lbl].append(dt_ms)
                    self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
                    self.assertEqual(at.session_state["bg_active_page"], canonical)

            self.assertEqual(api_calls["count"], 0, "Navigation must trigger ZERO external API requests")
            for lbl, vals in warm_ms.items():
                avg_ms = sum(vals) / len(vals)
                self.assertLess(avg_ms, 500.0, f"Warm navigation avg for {lbl} was {avg_ms:.1f} ms (>500ms)")

    def test_02_bitcoin_elliptic_mode_isolation_and_no_auto_inference(self) -> None:
        """Verify Bitcoin Mainnet never renders Elliptic TXID/Tri-Fusion, and Elliptic mode never auto-runs inference."""
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run(timeout=180)
        at.sidebar.radio[0].set_value("⌕  Phân tích giao dịch").run(timeout=180)
        self.assertEqual(at.session_state["tx_analysis_mode_radio"], "Bitcoin Mainnet")
        labels_btc = [ti.label for ti in at.text_input]
        self.assertTrue(any("Bitcoin Mainnet TXID" in x for x in labels_btc))
        self.assertFalse(any("Elliptic Transaction ID" in x for x in labels_btc))

        # Switch to Elliptic Research -> must show Elliptic form, NOT Bitcoin input, and NOT auto-run inference
        at.radio(key="tx_analysis_mode_radio").set_value("Elliptic Research").run(timeout=180)
        self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
        labels_ell = [ti.label for ti in at.text_input]
        self.assertTrue(any("Elliptic Transaction ID" in x for x in labels_ell))
        self.assertFalse(any("Bitcoin Mainnet TXID" in x for x in labels_ell))
        self.assertNotIn("bg_ell_last_inf", at.session_state)

        # Switch back to Bitcoin Mainnet -> clean isolation
        at.radio(key="tx_analysis_mode_radio").set_value("Bitcoin Mainnet").run(timeout=180)
        labels_btc2 = [ti.label for ti in at.text_input]
        self.assertTrue(any("Bitcoin Mainnet TXID" in x for x in labels_btc2))
        self.assertFalse(any("Elliptic Transaction ID" in x for x in labels_btc2))

    def test_03_single_cache_load_equivalence_xai_and_thread_safety(self) -> None:
        """Verify shared Elliptic dataset/model cache hits, prediction equivalence, XAI additivity, and thread safety."""
        rt1 = load_elliptic_phase6_runtime("cpu")
        c_after_1 = get_runtime_load_counters()
        rt2 = load_elliptic_phase6_runtime("cpu")
        c_after_2 = get_runtime_load_counters()

        # Cache hit: load counters must NOT increment on second call
        self.assertEqual(c_after_1["elliptic_dataset"], c_after_2["elliptic_dataset"])
        self.assertEqual(c_after_1["elliptic_runtime"], c_after_2["elliptic_runtime"])
        self.assertIs(rt1, rt2)

        # Prediction equivalence & thread safety across concurrent calls
        def _infer(_i: int):
            return run_elliptic_live_inference(rt1, 355163044, model_choice=ELLIPTIC_MODEL_CHOICES[0])

        with ThreadPoolExecutor(max_workers=3) as pool:
            outs = list(pool.map(_infer, range(3)))

        for o in outs:
            self.assertLess(o["live_vs_saved_abs_diff"], 5e-6)
            self.assertAlmostEqual(o["active_probability"], outs[0]["active_probability"], places=7)

        # XAI consistency & cached SHAP explainers
        x1 = generate_on_demand_elliptic_xai(rt1, 355163044, ig_steps=16)
        x2 = generate_on_demand_elliptic_xai(rt1, 355163044, ig_steps=16)
        self.assertLess(x1["rf_additivity_err"], 1e-10)
        self.assertLess(x1["xgb_additivity_err"], 1e-6)
        self.assertTrue(x2["cache_hit"])
        self.assertAlmostEqual(x1["p_tri_fusion"], x2["p_tri_fusion"], places=7)

    def test_04_vietnamese_localization_utc7_and_zero_plotly_deprecation_warnings(self) -> None:
        """Verify Vietnamese status/alert mapping, UTC->UTC+7 formatting, and ZERO Plotly deprecation warnings across all 7 pages."""
        import logging
        from web.ui_theme import (
            ALERT_LEVEL_ORDER_VI,
            format_vn_time,
            localize_alert_level,
            localize_review_status,
            localize_service_state,
        )

        self.assertEqual(localize_service_state("STOPPED"), "Đã dừng")
        self.assertEqual(localize_service_state("RUNNING"), "Đang hoạt động")
        self.assertEqual(localize_service_state("PAUSED"), "Tạm dừng")
        self.assertEqual(localize_alert_level("Below threshold"), "Dưới ngưỡng")
        self.assertEqual(localize_alert_level("Elevated anomaly"), "Bất thường")
        self.assertEqual(localize_alert_level("High anomaly"), "Bất thường cao")
        self.assertEqual(localize_alert_level("Very high anomaly"), "Bất thường rất cao")
        self.assertEqual(localize_review_status("UNREVIEWED"), "Chưa rà soát")
        self.assertEqual(
            ALERT_LEVEL_ORDER_VI,
            ["Dưới ngưỡng", "Bất thường", "Bất thường cao", "Bất thường rất cao"],
        )

        # UTC -> Asia/Ho_Chi_Minh (UTC+7) conversion check
        self.assertEqual(format_vn_time("2026-12-08T00:00:00Z"), "2026-12-08 07:00:00")
        self.assertEqual(format_vn_time("2026-12-08T18:30:15+00:00"), "2026-12-09 01:30:15")

        # Verify ZERO Streamlit deprecation warnings when visiting all 7 pages + all 5 research sections
        captured: list[str] = []

        class _WarnTrap(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                msg = record.getMessage()
                if "deprecated" in msg.lower() or "use_container_width" in msg.lower():
                    captured.append(msg)

        trap = _WarnTrap()
        st_logger = logging.getLogger("streamlit")
        st_logger.addHandler(trap)
        try:
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run(timeout=180)
            all_pages = [
                "◫  Tổng quan",
                "⌕  Phân tích giao dịch",
                "◉  Giám sát trực tiếp",
                "△  Cảnh báo",
                "☍  Mạng lưới giao dịch",
                "▤  Nghiên cứu mô hình",
                "⚙  Cài đặt",
            ]
            for lbl in all_pages:
                at.sidebar.radio[0].set_value(lbl).run(timeout=180)
                self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
            # Also check all 5 research sections
            at.sidebar.radio[0].set_value("▤  Nghiên cứu mô hình").run(timeout=180)
            for sec in ["Kết quả chính", "So sánh bài báo", "Ablation Study", "XAI Evaluation", "Thí nghiệm cũ"]:
                at.radio(key="bg_research_section_radio").set_value(sec).run(timeout=180)
                self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
        finally:
            st_logger.removeHandler(trap)

        self.assertEqual(captured, [], f"Unexpected Streamlit deprecation warnings: {captured[:3]}")

    def test_05_overview_time_filter_view_all_alerts_and_start_button(self) -> None:
        """Verify Overview time filter (1h/24h/7d), max-5 alerts, Xem tất cả navigation, and Start button."""
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run(timeout=180)
        self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
        # Verify time filter options and switching
        win_radio = at.radio(key="bg_ov_time_window")
        self.assertEqual(list(win_radio.options), ["1 giờ", "24 giờ", "7 ngày"])
        for opt in ["1 giờ", "7 ngày", "24 giờ"]:
            win_radio.set_value(opt).run(timeout=180)
            self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])

        # Verify at most 5 alerts shown on Overview
        if len(at.dataframe) > 0:
            self.assertLessEqual(len(at.dataframe[0].value), 5)

        # Verify Start/Resume/Open monitoring button exists
        btn_labels = [b.label for b in at.button]
        self.assertTrue(
            any(lbl in btn_labels for lbl in ("Bắt đầu giám sát", "Tiếp tục giám sát", "Mở giám sát trực tiếp")),
            btn_labels,
        )

        # Verify "Xem tất cả →" jumps directly to Cảnh báo
        at.button(key="bg_ov_view_all_alerts").click().run(timeout=180)
        self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
        self.assertEqual(at.session_state["bg_active_page"], "Cảnh báo")


if __name__ == "__main__":
    unittest.main()
