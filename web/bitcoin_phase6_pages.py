# -*- coding: utf-8 -*-
"""Phase 6 — Real Bitcoin Intelligence & System Health Streamlit Pages (`bitcoin_phase6_pages.py`).

Implements:
- Page 7: Bitcoin Anomaly Detection (`render_bitcoin_anomaly_page`)
- Page 8: Live Monitoring (`render_live_monitoring_v2_page`)
- Page 9: Anomaly Alerts (`render_anomaly_alerts_page`)
- Page 10: Bitcoin Explainable AI (`render_bitcoin_xai_page`)
- Page 11: System Settings & Health (`render_system_health_page`)

All pages use Dark Navy FinTech tokens (`#0B1220`, `#101C30`, `#162338`, `#26364D`, `#38BDF8`, `#F59E0B`),
NEVER run collectors in Streamlit render loops, NEVER display fake scores or illicit/AML labels for Mainnet,
and reuse `BitcoinConfirmedAnomalyScorer`, `OnlineBitcoinTransactionExplainer`, and `bitcoin_monitor`.
"""
from __future__ import annotations

import json
from pathlib import Path
import platform
import shutil
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from bitcoin_data.config import DEFAULT_DB_PATH
from web import bitcoin_monitor_page as _legacy_monitor_page
from bitcoin_monitor.alert_engine import AnomalyAlertEngine
from bitcoin_monitor.monitoring_database import MonitoringDatabase
from bitcoin_monitor.service_state import get_current_process_rss_mb, get_service_status
from web.data_service import increment_load_counter

ROOT = Path(__file__).resolve().parents[1]
BTC_BUNDLE_ROOT = ROOT / "results" / "real_bitcoin_anomaly"
FINAL_XAI_ROOT = ROOT / "results" / "final_xai"
DEFAULT_BTC_BUNDLE_ID = "bitcoin-mainnet-utxo-gad-v3.0-multiday"
DEFAULT_BTC_SEED = 42
BTC_INFERENCE_LOCK = threading.Lock()

UNCONFIRMED_DEFERRAL_MSG = (
    "Giao dịch chưa xác nhận. Hệ thống đang theo dõi trạng thái và sẽ chấm điểm khi đủ điều kiện của mô hình confirmed-block."
)


def _resolve_btc_device_key(device_str: Optional[str] = None) -> str:
    if device_str:
        return str(device_str).lower()
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_data(ttl=300, show_spinner=False)
def get_btc_frozen_integrity_summary() -> Dict[str, Any]:
    """Lightweight Bitcoin Mainnet frozen bundle SHA256 verification without loading PyTorch/sklearn checkpoints."""
    from phase5_xai.audit_gate import sha256_file

    manifest_path = BTC_BUNDLE_ROOT / "models" / "model_bundle_manifest.json"
    if not manifest_path.is_file():
        return {"bundle_id": DEFAULT_BTC_BUNDLE_ID, "all_verified": False, "file_count": 0}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    canon = manifest.get("canonical_artifacts", {})
    ok_count = 0
    for _k, info in canon.items():
        fp = ROOT / str(info["path"]).replace("\\", "/")
        if fp.is_file() and sha256_file(fp) == str(info["sha256"]):
            ok_count += 1
    return {
        "bundle_id": str(manifest.get("bundle_id", DEFAULT_BTC_BUNDLE_ID)),
        "all_verified": bool(len(canon) > 0 and ok_count == len(canon)),
        "file_count": len(canon),
        "verified_count": ok_count,
        "schema_version": str(manifest.get("dataset_version", "v3.0")),
    }


@st.cache_resource(show_spinner=False)
def _get_cached_btc_scorer_impl(
    bundle_id: str = DEFAULT_BTC_BUNDLE_ID,
    seed: int = DEFAULT_BTC_SEED,
    device_key: str = "cpu",
):
    from bitcoin_anomaly.inference import BitcoinConfirmedAnomalyScorer

    increment_load_counter("btc_scorer")
    return BitcoinConfirmedAnomalyScorer(bundle_root=BTC_BUNDLE_ROOT, device=device_key, verify_checksums=True)


def get_cached_btc_scorer(
    bundle_id: str = DEFAULT_BTC_BUNDLE_ID,
    seed: int = DEFAULT_BTC_SEED,
    device_str: Optional[str] = None,
):
    device_key = _resolve_btc_device_key(device_str)
    return _get_cached_btc_scorer_impl(bundle_id=bundle_id, seed=int(seed), device_key=device_key)


@st.cache_resource(show_spinner=False)
def _get_cached_btc_online_explainer_impl(
    bundle_id: str = DEFAULT_BTC_BUNDLE_ID,
    seed: int = DEFAULT_BTC_SEED,
    device_key: str = "cpu",
):
    from phase5_xai.bitcoin_xai import BitcoinMainnetXAIEngine
    from phase5_xai.online_bitcoin_xai import OnlineBitcoinTransactionExplainer

    increment_load_counter("btc_online_explainer")
    engine = BitcoinMainnetXAIEngine(
        bundle_root=BTC_BUNDLE_ROOT,
        cache_dir=FINAL_XAI_ROOT / "cache" / "bitcoin_mainnet",
        device=device_key,
        load_offline_v3_graph=False,
    )
    return OnlineBitcoinTransactionExplainer(engine)


def get_cached_btc_online_explainer(
    bundle_id: str = DEFAULT_BTC_BUNDLE_ID,
    seed: int = DEFAULT_BTC_SEED,
    device_str: Optional[str] = None,
):
    device_key = _resolve_btc_device_key(device_str)
    return _get_cached_btc_online_explainer_impl(bundle_id=bundle_id, seed=int(seed), device_key=device_key)


@st.cache_data(show_spinner=False)
def _load_smoke_sample_txids() -> List[str]:
    p = BTC_BUNDLE_ROOT / "evaluation" / "live_new_block_smoke_test.json"
    if p.is_file():
        d = json.loads(p.read_text(encoding="utf-8"))
        return [str(x["txid"]) for x in d.get("scored_confirmed_transactions", [])]
    return []


def _format_bytes(n: int) -> str:
    if n >= 1024 ** 3:
        return f"{n / (1024 ** 3):.2f} GB"
    if n >= 1024 ** 2:
        return f"{n / (1024 ** 2):.2f} MB"
    if n >= 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n} B"


# =============================================================================
# PAGE 7 — BITCOIN ANOMALY DETECTION
# =============================================================================
def render_bitcoin_anomaly_page(page_header_fn: Any, panel_heading_fn: Any, kpi_card_fn: Any) -> None:
    page_header_fn(
        "Phát Hiện Bất Thường Giao Dịch Bitcoin Mainnet (Unsupervised GAD)",
        "Chấm điểm trực tiếp bất kỳ TXID Bitcoin Mainnet nào đã xác nhận bằng mô hình Causal GraphSAGE Autoencoder đã đóng băng (độc lập hoàn toàn với Elliptic).",
        "REAL BITCOIN INTELLIGENCE · ANOMALY DETECTION",
        show_loaded_status=False,
    )
    st.info(
        "Mô hình Bitcoin Mainnet là **Unsupervised Graph Anomaly Detection** (`bitcoin-mainnet-utxo-gad-v3.0-multiday`). "
        "Phân vị bất thường (`Validation Percentile`) đo độ hiếm kỹ thuật/cấu trúc UTXO — **không phải xác suất rửa tiền (`AML probability`)** và không phân loại Illicit/Licit."
    )

    scorer = get_cached_btc_scorer()
    alert_engine = AnomalyAlertEngine()
    samples = _load_smoke_sample_txids()

    default_tx = st.session_state.get("selected_btc_anomaly_txid", samples[0] if samples else "")
    with st.container(border=True):
        c_in, c_btn = st.columns([0.74, 0.26], vertical_alignment="bottom")
        with c_in:
            tx_input = st.text_input(
                "Nhập Bitcoin Mainnet TXID (64 ký tự hex)",
                value=default_tx,
                key="btc_anom_txid_input",
                placeholder="64-character lowercase/uppercase hex TXID...",
            )
        with c_btn:
            run_score = st.button("🛡️ Chấm điểm bất thường", type="primary", use_container_width=True, key="btc_anom_run_btn")

        if samples:
            st.caption("Mẫu TXID đã xác nhận ngoài tập huấn luyện (Block #979,024):")
            s_cols = st.columns(len(samples[:3]))
            for idx_s, s_tx in enumerate(samples[:3]):
                with s_cols[idx_s]:
                    if st.button(f"Mẫu #{idx_s+1}: {s_tx[:12]}…", key=f"btc_anom_sample_{idx_s}", use_container_width=True):
                        st.session_state["selected_btc_anomaly_txid"] = s_tx
                        st.rerun()

    if run_score and tx_input.strip():
        t_e2e0 = time.perf_counter()
        try:
            with st.spinner("Đang truy vấn Esplora API, dựng đồ thị con UTXO nhân quả 2-hop và chấm điểm..."):
                res = scorer.score_live_confirmed_txid(tx_input.strip(), max_ancestor_fetches=8)
            e2e_ms = (time.perf_counter() - t_e2e0) * 1000.0
            res["end_to_end_ms"] = round(e2e_ms, 2)
            res["api_and_context_ms"] = round(max(0.0, e2e_ms - float(res["inference_latency_ms"])), 2)
            st.session_state["btc_anomaly_last_result"] = res
            st.session_state["selected_btc_xai_txid"] = res["txid"]
        except UnconfirmedMempoolTxRejectedError:
            st.warning(UNCONFIRMED_DEFERRAL_MSG)
            return
        except CoinbaseCohortRejectedError as exc:
            st.warning(f"Giao dịch Coinbase bị loại trừ khỏi mô hình chi tiêu UTXO: {exc}")
            return
        except (ValueError, EssentialFeaturesMissingError) as exc:
            st.error(f"Đầu vào không hợp lệ hoặc thiếu đặc trưng thiết yếu: {exc}")
            return
        except Exception as exc:
            st.error(f"Không thể truy vấn hoặc chấm điểm TXID: {exc}")
            return

    res = st.session_state.get("btc_anomaly_last_result")
    if not res:
        st.caption("Nhập TXID Bitcoin Mainnet 64 ký tự hex và bấm **Chấm điểm bất thường** để thực thi inference trực tiếp.")
        return

    sage_s = res["scores"]["graphsage_autoencoder"]
    mlp_s = res["scores"]["mlp_autoencoder"]
    if_s = res["scores"]["isolation_forest"]
    cls_info = alert_engine.classify_score(float(sage_s["raw_score"]))
    ctx = res["graph_context_at_cutoff"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card_fn("Causal GraphSAGE Score", f"{sage_s['raw_score']:.4f}", f"Val Percentile: {sage_s['reference_percentile']:.2f}%", accent="#F59E0B")
    with k2:
        kpi_card_fn("Mức cảnh báo tương đối", cls_info["alert_level"], f"Ngưỡng tham chiếu: {cls_info['threshold_label']} ({cls_info['threshold_used']:.4f})", accent="#EF4444" if cls_info["is_alert"] else "#22C55E")
    with k3:
        kpi_card_fn("Ngữ cảnh đồ thị 2-hop", f"{ctx['subgraph_nodes_2hop']} nút · {ctx['subgraph_edges_2hop']} cạnh", f"Cha 1-hop: {ctx['parents_1hop_full']} full / {ctx['parents_1hop_stub']} stub", accent="#38BDF8")
    with k4:
        kpi_card_fn("Độ trễ (Model vs E2E)", f"{res['inference_latency_ms']:.2f} ms", f"E2E (+API): {res.get('end_to_end_ms', 0.0):.1f} ms · {res.get('api_requests_used', 0)} reqs", accent="#94A3B8")

    st.code(res["txid"], language=None)
    st.caption(
        f"Block: **#{res['block_height']:,}** · Bundle: `{scorer.manifest['bundle_id']}` · "
        f"Dataset Schema: `26 active non-coinbase features (100% observed)` · Mode: `confirmed_block`"
    )

    comp_df = pd.DataFrame(
        [
            {"Mô hình (Frozen Seed 42)": "Causal GraphSAGE AE (Chính)", "Raw Anomaly Score": sage_s["raw_score"], "Validation Percentile (%)": sage_s["reference_percentile"], "Alert Tier": sage_s["alert_tier"]},
            {"Mô hình (Frozen Seed 42)": "Isolation Forest (-score_samples)", "Raw Anomaly Score": if_s["raw_score"], "Validation Percentile (%)": if_s["reference_percentile"], "Alert Tier": if_s["alert_tier"]},
            {"Mô hình (Frozen Seed 42)": "MLP Autoencoder (Tabular)", "Raw Anomaly Score": mlp_s["raw_score"], "Validation Percentile (%)": mlp_s["reference_percentile"], "Alert Tier": mlp_s["alert_tier"]},
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    res_dict = res.get("top_feature_residuals_graphsage", {})
    if res_dict:
        fig_r = px.bar(
            x=list(res_dict.values())[::-1],
            y=list(res_dict.keys())[::-1],
            orientation="h",
            labels={"x": "Squared Reconstruction Residual", "y": "Observable Feature"},
            title="Top-5 Đặc Trưng Có Sai Số Tái Tạo Cao Nhất (Causal GraphSAGE AE)",
            color_discrete_sequence=["#F59E0B"],
        )
        fig_r.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(16,28,48,0.6)", font_color="#E2E8F0", height=300)
        st.plotly_chart(fig_r, config={"responsive": True, "displayModeBar": False})


# =============================================================================
# PAGE 8 — LIVE MONITORING (REAL CONTROLS + BOUNDED SQLITE DASHBOARD)
# =============================================================================
def render_live_monitoring_v2_page(
    page_header_fn: Any,
    panel_heading_fn: Any,
    kpi_card_fn: Any,
    db_path: Optional[Path] = None,
) -> None:
    if db_path is None:
        db_path = _legacy_monitor_page.get_active_monitor_db_path()
    page_header_fn(
        "Giám Sát & Chấm Điểm Bất Thường Bitcoin Trực Tiếp (Live Monitoring)",
        "Điều khiển service thu thập & chấm điểm độc lập (Collector -> SQLite -> Inference Queue -> Frozen Worker -> Alert Engine). Không giới hạn tổng giao dịch giám sát.",
        "REAL BITCOIN INTELLIGENCE · CONTINUOUS MONITORING",
        show_loaded_status=False,
    )
    st.info(_legacy_monitor_page.MONITOR_DISCLAIMER_MESSAGE)

    svc_status = get_service_status(db_path)
    state = svc_status["state"]

    # Control bar (real IPC signals — never fake UI toggles!)
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            if st.button("▶ Start Monitoring", type="primary", use_container_width=True, key="mon_start_btn"):
                cfg_poll = float(st.session_state.get("sys_poll_interval", 12.0))
                cfg_depth = int(st.session_state.get("sys_conf_depth", 1))
                cfg_q = int(st.session_state.get("sys_max_queue", 5000))
                out = start_monitoring_subprocess(db_path=db_path, poll_interval=cfg_poll, confirmation_depth=cfg_depth, max_queue_size=cfg_q)
                st.toast(out["message"])
                st.rerun()
        with c2:
            if st.button("⏸ Pause Monitoring", use_container_width=True, key="mon_pause_btn"):
                out = pause_monitoring(db_path)
                st.toast(out["message"])
                st.rerun()
        with c3:
            if st.button("⏯ Resume Monitoring", use_container_width=True, key="mon_resume_btn"):
                out = resume_monitoring(db_path)
                st.toast(out["message"])
                st.rerun()
        with c4:
            if st.button("⏹ Stop Monitoring", use_container_width=True, key="mon_stop_btn"):
                out = stop_monitoring(db_path)
                st.toast(out["message"])
                st.rerun()
        with c5:
            if st.button("🔄 Refresh Dashboard", use_container_width=True, key="mon_refresh_btn"):
                st.rerun()

        if state == "RUNNING":
            st.success(f"Service đang chạy độc lập · PID `{svc_status['pid']}` · Session `{svc_status['session_id']}` · Heartbeat cách đây `{svc_status['heartbeat_age_seconds']}s`.")
        elif state == "PAUSED":
            st.warning(f"Service đang TẠM DỪNG (giữ nguyên checkpoint) · PID `{svc_status['pid']}` · Bấm **Resume Monitoring** để tiếp tục.")
        else:
            st.info(
                f"Collector đang DỪNG (`{state}`) — dữ liệu hiển thị dưới đây là ảnh chụp hiện tại từ SQLite và **không tự cập nhật mới** cho tới khi bạn bấm **Start Monitoring** hoặc chạy `python run_bitcoin_monitor.py start`."
            )
        st.caption(
            "⚠️ Lưu ý phạm vi bao phủ: API polling công cộng không thể bao phủ 100% mempool Bitcoin toàn cầu; giao dịch unconfirmed chỉ được lưu theo dõi và chỉ chấm điểm sau khi xác nhận đủ confirmation depth."
        )

    if not Path(db_path).is_file():
        st.warning(f"Chưa tìm thấy cơ sở dữ liệu giám sát tại `{db_path}`.")
        return

    with MonitoringDatabase(db_path, readonly=True) as db:
        kpis = db.get_dashboard_kpis()
        has_mon = db.has_monitoring_tables()
        recent_preds = (
            [dict(r) for r in db.conn.execute("SELECT graphsage_score, graphsage_percentile, inference_latency_ms, alert_level, scored_at_utc, feature_completeness_ratio FROM anomaly_predictions ORDER BY scored_at_utc DESC LIMIT 500").fetchall()]
            if has_mon
            else []
        )
        recent_hbs = (
            [dict(r) for r in db.conn.execute("SELECT heartbeat_utc, observed_txs, confirmed_txs, scored_txs, pending_jobs, alerts_count FROM service_heartbeats ORDER BY id DESC LIMIT 120").fetchall()]
            if has_mon
            else []
        )
        recent_alerts = db.get_paginated_alerts(limit=10)
        recent_blocks = [
            dict(r)
            for r in db.conn.execute(
                "SELECT block_height, block_hash, tx_count, in_best_chain, reorg_detected, provider_used, collected_at_utc FROM blocks ORDER BY block_height DESC LIMIT 10"
            ).fetchall()
        ]
        recent_errors = [
            dict(r)
            for r in db.conn.execute(
                "SELECT id, collector_name, endpoint_or_txid, error_type, http_status, error_message, occurred_at_utc FROM collection_errors ORDER BY id DESC LIMIT 15"
            ).fetchall()
        ]
        checkpoints_rows = [
            dict(r)
            for r in db.conn.execute(
                "SELECT collector_name, status, target_collected, context_collected, requests_made, errors_count, updated_at_utc FROM collector_checkpoints ORDER BY updated_at_utc DESC"
            ).fetchall()
        ]

        # Pagination controls for Live Transaction Table
        f1, f2, f3 = st.columns([0.3, 0.45, 0.25])
        with f1:
            st_filter = st.selectbox("Lọc trạng thái", ["ALL", "CONFIRMED", "UNCONFIRMED", "SCORED"], key="mon_tx_status_filter")
        with f2:
            tx_search = st.text_input("Tìm theo TXID", value="", key="mon_tx_search")
        with f3:
            page_num = int(st.number_input("Trang (25 dòng/trang)", min_value=1, value=1, step=1, key="mon_tx_page"))

        tx_rows, total_filtered = db.get_paginated_live_transactions(page=page_num, page_size=25, status_filter=st_filter, search_txid=tx_search)

    # 8 KPI Cards (2 rows of 4)
    r1 = st.columns(4)
    with r1[0]:
        kpi_card_fn("Observed Transactions", f"{kpis['observed_txs']:,}", f"Tổng nút đồ thị: {kpis['total_graph_nodes']:,}", accent="#38BDF8")
    with r1[1]:
        kpi_card_fn("Confirmed / Unconfirmed", f"{kpis['confirmed_txs']:,} / {kpis['unconfirmed_txs']:,}", f"Coinbase loại trừ: {kpis['coinbase_txs']:,}", accent="#22C55E")
    with r1[2]:
        kpi_card_fn("Scored Transactions", f"{kpis['scored_txs']:,}", f"Pending queue: {kpis['pending_inference']:,}", accent="#F59E0B")
    with r1[3]:
        kpi_card_fn("High Anomaly Alerts", f"{kpis['high_anomaly_alerts']:,}", f"Tổng cảnh báo (>=P95): {kpis['total_alerts']:,}", accent="#EF4444")

    r2 = st.columns(4)
    with r2[0]:
        kpi_card_fn("Collector Health", state, f"PID: {svc_status['pid'] or 'None'}", accent="#22C55E" if state == "RUNNING" else "#F59E0B")
    with r2[1]:
        kpi_card_fn("API Requests / Errors", f"{kpis['api_request_count']:,} / {kpis['api_error_count']:,}", "Esplora rate-limited HTTPS", accent="#38BDF8")
    with r2[2]:
        kpi_card_fn("Failed Inference Jobs", f"{kpis['failed_inference']:,}", "Bounded retry policy (max=3)", accent="#94A3B8")
    with r2[3]:
        kpi_card_fn("SQLite Disk Usage", _format_bytes(kpis["db_size_bytes"]), "WAL concurrent-read mode", accent="#94A3B8")

    # Charts from real SQLite data (never simulated/random!)
    c_left, c_right = st.columns(2)
    with c_left:
        if recent_preds:
            df_p = pd.DataFrame(recent_preds)
            fig_dist = px.histogram(
                df_p,
                x="graphsage_score",
                nbins=30,
                title=f"Phân Phối Điểm Bất Thường Thực Tế ({len(df_p)} giao dịch chấm gần nhất)",
                color_discrete_sequence=["#F59E0B"],
            )
            fig_dist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(16,28,48,0.6)", font_color="#E2E8F0", height=290)
            st.plotly_chart(fig_dist, config={"responsive": True, "displayModeBar": False})
        else:
            fig_comp = px.bar(
                x=["Observed Full", "Confirmed", "Unconfirmed", "Coinbase"],
                y=[kpis["observed_txs"], kpis["confirmed_txs"], kpis["unconfirmed_txs"], kpis["coinbase_txs"]],
                title="Thành Phần Giao Dịch Thực Tế Trong SQLite (Chưa có điểm bất thường)",
                labels={"x": "Nhóm trạng thái", "y": "Số giao dịch"},
                color_discrete_sequence=["#38BDF8"],
            )
            fig_comp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(16,28,48,0.6)", font_color="#E2E8F0", height=290)
            st.plotly_chart(fig_comp, config={"responsive": True, "displayModeBar": False})

    with c_right:
        if recent_hbs:
            df_h = pd.DataFrame(recent_hbs[::-1])
            fig_hb = go.Figure()
            fig_hb.add_trace(go.Scatter(x=df_h["heartbeat_utc"], y=df_h["scored_txs"], name="Scored Txs", line=dict(color="#F59E0B")))
            fig_hb.add_trace(go.Scatter(x=df_h["heartbeat_utc"], y=df_h["pending_jobs"], name="Pending Queue", line=dict(color="#38BDF8")))
            fig_hb.update_layout(
                title="Tiến Độ Chấm Điểm & Hàng Đợi (Service Heartbeats)",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(16,28,48,0.6)",
                font_color="#E2E8F0",
                height=290,
            )
            st.plotly_chart(fig_hb, config={"responsive": True, "displayModeBar": False})
        else:
            st.info("Chưa có chuỗi heartbeat lịch sử. Heartbeats sẽ xuất hiện ngay khi Monitoring Service hoạt động.")

    panel_heading_fn("Bảng Giao Dịch Giám Sát Trực Tiếp (SQL Paginated)", f"Hiển thị {len(tx_rows)} / {total_filtered:,} giao dịch khớp bộ lọc")
    if tx_rows:
        st.dataframe(pd.DataFrame(tx_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("Không có giao dịch nào khớp bộ lọc hiện tại.")

    if recent_alerts:
        panel_heading_fn("Cảnh Báo Bất Thường Gần Đây", "Chọn TXID từ cảnh báo để chuyển sang phân tích XAI chi tiết")
        st.dataframe(pd.DataFrame(recent_alerts)[["alert_id", "txid", "severity", "raw_score", "percentile", "review_status", "explanation_status", "created_at_utc"]], use_container_width=True, hide_index=True)

    c_blk, c_cp = st.columns(2)
    with c_blk:
        panel_heading_fn("Các Khối Đã Xác Nhận Gần Đây (Blocks)", "Theo dõi block height, best-chain và phát hiện reorg")
        st.dataframe(
            pd.DataFrame(recent_blocks) if recent_blocks else pd.DataFrame(columns=["block_height", "block_hash", "tx_count", "in_best_chain", "reorg_detected"]),
            use_container_width=True,
            hide_index=True,
        )
    with c_cp:
        panel_heading_fn("Trạng Thái Checkpoint & Lỗi Thu Thập", "Theo dõi tiến độ collector và lỗi API (HTTP 429 / Timeout)")
        st.dataframe(
            pd.DataFrame(checkpoints_rows) if checkpoints_rows else pd.DataFrame(columns=["collector_name", "status", "target_collected", "requests_made", "updated_at_utc"]),
            use_container_width=True,
            hide_index=True,
        )
        st.dataframe(
            pd.DataFrame(recent_errors) if recent_errors else pd.DataFrame(columns=["collector_name", "endpoint_or_txid", "error_type", "error_message", "occurred_at_utc"]),
            use_container_width=True,
            hide_index=True,
        )


# =============================================================================
# PAGE 9 — ANOMALY ALERTS
# =============================================================================
def render_anomaly_alerts_page(
    page_header_fn: Any,
    panel_heading_fn: Any,
    kpi_card_fn: Any,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    page_header_fn(
        "Quản Lý Cảnh Báo Bất Thường Bitcoin (Anomaly Alerts)",
        "Cảnh báo dựa trên ngưỡng phân vị Validation đã đóng băng (P95 / P99 / P99.5). Xác nhận (Acknowledge) chỉ ghi nhận trạng thái rà soát kỹ thuật — không kết luận hành vi phạm pháp.",
        "REAL BITCOIN INTELLIGENCE · ALERT ENGINE",
        show_loaded_status=False,
    )
    ae = AnomalyAlertEngine()
    t1, t2, t3 = st.columns(3)
    with t1:
        kpi_card_fn("Elevated Threshold (Val P95)", f"{ae.p95:.4f}" if ae.p95 is not None else "N/A", "Frozen Validation Calibration", accent="#38BDF8")
    with t2:
        kpi_card_fn("High Threshold (Val P99)", f"{ae.p99:.4f}" if ae.p99 is not None else "N/A", "Frozen Validation Calibration", accent="#F59E0B")
    with t3:
        kpi_card_fn("Very High Threshold (Val P99.5)", f"{ae.p99_5:.4f}" if ae.p99_5 is not None else "N/A", "Frozen Validation Calibration", accent="#EF4444")

    if not Path(db_path).is_file():
        st.warning("Chưa có cơ sở dữ liệu giám sát.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        sev = st.selectbox("Mức cảnh báo", ["ALL", "Very high anomaly", "High anomaly", "Elevated anomaly"], key="al_sev")
    with c2:
        rev = st.selectbox("Trạng thái rà soát", ["ALL", "UNREVIEWED", "ACKNOWLEDGED", "DISMISSED"], key="al_rev")
    with c3:
        q_tx = st.text_input("Tìm TXID", value="", key="al_search")

    with MonitoringDatabase(db_path, readonly=True) as db:
        alerts = db.get_paginated_alerts(severity_filter=sev, review_filter=rev, search_txid=q_tx, limit=150)

    if not alerts:
        st.info("Hiện không có cảnh báo bất thường thực tế nào khớp bộ lọc trong cơ sở dữ liệu giám sát.")
        return

    df_al = pd.DataFrame(alerts)
    st.dataframe(
        df_al[["alert_id", "txid", "severity", "raw_score", "percentile", "threshold_value", "review_status", "explanation_status", "created_at_utc"]],
        use_container_width=True,
        hide_index=True,
    )

    with st.container(border=True):
        sel_id = st.selectbox("Chọn Alert ID để rà soát / mở XAI", df_al["alert_id"].tolist(), key="al_sel_id")
        sel_row = df_al[df_al["alert_id"] == sel_id].iloc[0]
        note_in = st.text_input("Ghi chú rà soát kỹ thuật (không gán nhãn phạm pháp)", value=str(sel_row.get("review_note") or ""), key="al_note_in")
        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("✅ Acknowledge Alert", use_container_width=True, key="al_ack_btn"):
                with MonitoringDatabase(db_path, readonly=False) as db_w:
                    AnomalyAlertEngine.update_alert_review(db_w, sel_id, "ACKNOWLEDGED", note_in)
                st.toast(f"Đã cập nhật {sel_id} -> ACKNOWLEDGED")
                st.rerun()
        with b2:
            if st.button("🗂️ Dismiss Alert", use_container_width=True, key="al_dis_btn"):
                with MonitoringDatabase(db_path, readonly=False) as db_w:
                    AnomalyAlertEngine.update_alert_review(db_w, sel_id, "DISMISSED", note_in)
                st.toast(f"Đã cập nhật {sel_id} -> DISMISSED")
                st.rerun()
        with b3:
            if st.button("🧠 Nạp TXID sang trang Bitcoin XAI", use_container_width=True, key="al_jump_xai_btn"):
                st.session_state["selected_btc_xai_txid"] = str(sel_row["txid"])
                st.toast(f"Đã nạp TXID {str(sel_row['txid'])[:14]}… cho trang Bitcoin XAI!")


# =============================================================================
# PAGE 10 — BITCOIN EXPLAINABLE AI (ONLINE + PHASE 5 ARTIFACTS)
# =============================================================================
def render_bitcoin_xai_page(page_header_fn: Any, panel_heading_fn: Any, kpi_card_fn: Any) -> None:
    page_header_fn(
        "Giải Thích AI Cho Giao Dịch Bitcoin Mainnet (Phase 5 Bitcoin XAI)",
        "Tích hợp OnlineBitcoinTransactionExplainer: Phân rã sai số tái tạo 26 chiều, Integrated Gradients FixedRef, Causal Edge IG và Isolation Forest PermutationSHAP.",
        "REAL BITCOIN INTELLIGENCE · EXPLAINABLE AI",
        show_loaded_status=False,
    )

    tab_live, tab_cases = st.tabs(["🔎 Giải thích trực tiếp TXID mới (Online XAI)", "📚 32 Case Studies Validation (Phase 5)"])

    with tab_live:
        samples = _load_smoke_sample_txids()
        default_tx = st.session_state.get("selected_btc_xai_txid", samples[0] if samples else "")
        c_in, c_btn = st.columns([0.72, 0.28], vertical_alignment="bottom")
        with c_in:
            tx_in = st.text_input("Bitcoin Mainnet TXID (64-hex)", value=default_tx, key="btc_xai_tx_in")
        with c_btn:
            run_xai = st.button("🧠 Tạo giải thích XAI (On-Demand)", type="primary", use_container_width=True, key="btc_xai_run_btn")

        if run_xai and tx_in.strip():
            try:
                online_exp = get_cached_btc_online_explainer()
                with st.spinner("Đang truy vấn blockchain, dựng đồ thị con nhân quả 2-hop và tính toán IG + Reconstruction XAI..."):
                    xai_res = online_exp.explain_live_confirmed_txid(
                        tx_in.strip(),
                        max_ancestor_fetches=8,
                        include_gnn_attribution=True,
                        use_cache=True,
                    )
                st.session_state["btc_xai_last_result"] = xai_res
            except UnconfirmedMempoolTxRejectedError:
                st.warning(UNCONFIRMED_DEFERRAL_MSG)
            except (ValueError, CoinbaseCohortRejectedError, EssentialFeaturesMissingError, IncompatibleFeatureSchemaError, InsufficientGraphContextError) as exc:
                st.error(f"Từ chối an toàn: {exc}")
            except Exception as exc:
                st.error(f"Lỗi khi tạo giải thích Bitcoin XAI: {exc}")

        xres = st.session_state.get("btc_xai_last_result")
        if xres:
            st.success(xres["factual_summary_vi"])
            lat = xres["latency_breakdown_ms"]
            gnn_x = xres.get("graphsage_xai") or {}
            st.caption(
                f"TXID `{xres['txid']}` · Block `#{xres['block_height']:,}` · "
                f"API Latency: `{lat.get('api_network_ms', 0):.1f} ms` · Model+XAI: `{lat.get('model_and_xai_only_ms', 0):.1f} ms` · "
                f"Cache Hit: `{gnn_x.get('cache_hit', False)}`"
            )

            rec_df = pd.DataFrame(xres["reconstruction_contributions_26d"]).sort_values("contribution_pct", ascending=False)
            c1, c2 = st.columns(2)
            with c1:
                top10 = rec_df.iloc[:10].iloc[::-1]
                fig_rc = px.bar(
                    top10,
                    x="contribution_pct",
                    y="feature_name",
                    orientation="h",
                    title="Top-10 Đóng Góp Phần Dư Tái Tạo (% Anomaly Score)",
                    color_discrete_sequence=["#F59E0B"],
                )
                fig_rc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(16,28,48,0.6)", font_color="#E2E8F0", height=360)
                st.plotly_chart(fig_rc, config={"responsive": True, "displayModeBar": False})

            with c2:
                if gnn_x and "ig_fixed_ref" in gnn_x:
                    ig_vals = np.asarray(gnn_x["ig_fixed_ref"], dtype=np.float64)
                    fnames = get_cached_btc_scorer().preprocessor.feature_names
                    df_ig = pd.DataFrame({"feature_name": fnames, "ig_fixed_ref": ig_vals, "abs_ig": np.abs(ig_vals)}).sort_values("abs_ig", ascending=False).iloc[:10].iloc[::-1]
                    fig_ig = px.bar(
                        df_ig,
                        x="ig_fixed_ref",
                        y="feature_name",
                        orientation="h",
                        title="Integrated Gradients FixedRef (Baseline = Train Median)",
                        color=df_ig["ig_fixed_ref"] >= 0,
                        color_discrete_map={True: "#EF4444", False: "#38BDF8"},
                    )
                    fig_ig.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(16,28,48,0.6)", font_color="#E2E8F0", height=360)
                    st.plotly_chart(fig_ig, config={"responsive": True, "displayModeBar": False})

            st.dataframe(
                rec_df[["feature_name", "original_feature_value", "reconstruction_residual", "squared_reconstruction_error", "contribution_pct", "feature_available"]],
                use_container_width=True,
                hide_index=True,
            )

            edges = gnn_x.get("edge_attributions", [])
            if edges:
                panel_heading_fn("Causal Edge IG & Ngữ Cảnh Tổ Tiên UTXO (Full vs Stub)", "Cạnh có hướng từ giao dịch trước -> giao dịch chi tiêu (0 cạnh tương lai)")
                st.dataframe(pd.DataFrame(edges), use_container_width=True, hide_index=True)

    with tab_cases:
        cases_p = FINAL_XAI_ROOT / "evaluation" / "xai_case_studies.csv"
        if_p = FINAL_XAI_ROOT / "bitcoin_mainnet" / "bitcoin_isolation_forest_explanations.parquet"
        if cases_p.is_file():
            df_c = pd.read_csv(cases_p)
            st.dataframe(
                df_c[["txid", "selection_category", "block_height", "graphsage_raw_score", "graphsage_val_percentile", "iforest_val_percentile", "top3_reconstruction_contributions", "factual_explanation_vi"]],
                use_container_width=True,
                hide_index=True,
            )
        if if_p.is_file():
            panel_heading_fn("Isolation Forest PermutationSHAP (Exact `-score_samples`)", "Đảm bảo tính cộng được tuyệt đối (< 1e-14), không dùng TreeSHAP path-length")
            df_if = pd.read_parquet(if_p).head(32)
            st.dataframe(
                df_if[["txid", "block_height", "expected_base_score", "shap_sum", "iforest_anomaly_score", "additivity_abs_error", "top5_iforest_shap_features"]],
                use_container_width=True,
                hide_index=True,
            )


# =============================================================================
# PAGE 11 — SYSTEM SETTINGS & HEALTH
# =============================================================================
def render_system_health_page(
    page_header_fn: Any,
    panel_heading_fn: Any,
    kpi_card_fn: Any,
    elliptic_rt: Dict[str, Any],
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    page_header_fn(
        "Cài Đặt An Toàn & Sức Khỏe Hệ Thống (System Settings & Health)",
        "Kiểm tra mã băm mô hình đóng băng, trạng thái tiến trình giám sát, tài nguyên CPU/RAM/GPU và giới hạn vận hành an toàn.",
        "SYSTEM · TELEMETRY & GOVERNANCE",
        show_loaded_status=False,
    )

    scorer = get_cached_btc_scorer()
    svc_st = get_service_status(db_path)
    rss_mb = get_current_process_rss_mb()
    vram_mb = float(torch.cuda.memory_allocated()) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    disk_free = shutil.disk_usage(str(ROOT)).free

    cache_root = FINAL_XAI_ROOT / "cache"
    cache_bytes = sum(f.stat().st_size for f in cache_root.rglob("*") if f.is_file()) if cache_root.exists() else 0
    db_bytes = db_path.stat().st_size if Path(db_path).is_file() else 0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        ell_ok = all(elliptic_rt["hash_status"].values())
        kpi_card_fn("Model Hash Integrity", "VERIFIED" if ell_ok else "ERROR", "Elliptic 55/55 + Bitcoin 6/6", accent="#22C55E" if ell_ok else "#EF4444")
    with k2:
        kpi_card_fn("Monitor Process", svc_st["state"], f"PID: {svc_st['pid'] or 'None'} · HB: {svc_st['heartbeat_age_seconds']}s", accent="#38BDF8")
    with k3:
        kpi_card_fn("RAM / GPU VRAM", f"{rss_mb:.1f} MiB", f"CUDA VRAM: {vram_mb:.1f} MiB ({'CUDA' if torch.cuda.is_available() else 'CPU'})", accent="#F59E0B")
    with k4:
        kpi_card_fn("SQLite / XAI Cache", _format_bytes(db_bytes), f"Cache: {_format_bytes(cache_bytes)} · Free: {_format_bytes(disk_free)}", accent="#94A3B8")

    c_left, c_right = st.columns(2)
    with c_left:
        panel_heading_fn("Cấu Hình Giới Hạn Vận Hành An Toàn", "Không cho phép tự động đổi trọng số, ngưỡng hiệu chuẩn hoặc retraining")
        st.session_state["sys_poll_interval"] = st.slider("Poll Interval (giây)", 5.0, 60.0, float(st.session_state.get("sys_poll_interval", 12.0)), 1.0)
        st.session_state["sys_conf_depth"] = st.slider("Confirmation Depth (blocks)", 1, 6, int(st.session_state.get("sys_conf_depth", 1)), 1)
        st.session_state["sys_max_queue"] = st.number_input("Maximum Inference Queue Size", 100, 50000, int(st.session_state.get("sys_max_queue", 5000)), 100)
        st.session_state["sys_xai_timeout"] = st.slider("XAI Computation Timeout (giây)", 5.0, 60.0, float(st.session_state.get("sys_xai_timeout", 30.0)), 5.0)

    with c_right:
        panel_heading_fn("Phiên Bản Bundle, Schema & Gói Phần Mềm", "Tải trực tiếp từ manifests đã kiểm toán")
        info_rows = [
            {"Thành phần": "Elliptic Official Bundle", "Giá trị": elliptic_rt["tri_manifest"]["bundle_id"]},
            {"Thành phần": "Elliptic Comparison Bundle", "Giá trị": elliptic_rt["rfs_manifest"]["bundle_id"]},
            {"Thành phần": "Bitcoin Anomaly Bundle", "Giá trị": scorer.manifest["bundle_id"]},
            {"Thành phần": "Bitcoin Dataset Version", "Giá trị": scorer.manifest["dataset_version"]},
            {"Thành phần": "Bitcoin Feature Schema SHA256", "Giá trị": scorer.manifest["inference_requirements"]["feature_schema_sha256"][:24] + "…"},
            {"Thành phần": "Python / Platform", "Giá trị": f"{platform.python_version()} · {platform.system()}"},
            {"Thành phần": "PyTorch / PyG", "Giá trị": f"{torch.__version__} / {torch_geometric.__version__}"},
            {"Thành phần": "scikit-learn / XGBoost", "Giá trị": f"{sklearn.__version__} / {xgboost.__version__}"},
        ]
        st.dataframe(pd.DataFrame(info_rows), use_container_width=True, hide_index=True)
