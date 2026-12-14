# -*- coding: utf-8 -*-
"""BlockGuard AI — Core Product Pages 1–4 (`ui_pages_core.py`).

1. Tổng quan (`render_overview_page`)
2. Phân tích giao dịch (`render_transaction_analysis_page`) — Bitcoin Mainnet (default) & Elliptic Research
3. Giám sát trực tiếp (`render_live_monitoring_page`) — @st.fragment partial refresh
4. Cảnh báo (`render_alerts_page`)
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from bitcoin_monitor.monitoring_database import MonitoringDatabase
from bitcoin_monitor.service_state import get_service_status
from web import bitcoin_monitor_page as _monitor_cfg
from web.ui_theme import (
    ALERT_LEVEL_COLOR_VI,
    ALERT_LEVEL_ORDER_VI,
    COLORS,
    format_vn_time,
    localize_alert_level,
    localize_review_status,
    localize_service_state,
    localize_tx_status,
    render_kpi_card,
    render_page_title,
    render_plotly,
    render_section_title,
    render_status_badge,
    style_minimal_plotly,
    style_severity_dataframe,
)

TX_MODES = ["Bitcoin Mainnet", "Elliptic Research"]


def _severity_color(sev: str) -> str:
    s = str(sev)
    if "Very high" in s or "Illicit" in s:
        return COLORS["critical"]
    if "High" in s:
        return COLORS["warning"]
    if "Elevated" in s:
        return COLORS["accent"]
    return COLORS["success"]


def _short_tx(txid: str) -> str:
    s = str(txid)
    return f"{s[:10]}…{s[-6:]}" if len(s) > 20 else s


def _build_btc_2d_graph_figure(target_txid: str, edges: List[Dict[str, Any]]) -> go.Figure:
    """Auto-fitted 2D directed UTXO graph highlighting full vs stub nodes & Causal Edge IG."""
    import networkx as nx

    g = nx.DiGraph()
    g.add_node(target_txid, kind="target")
    for e in edges[:24]:
        u = str(e["source_txid"])
        v = str(e["spending_txid"])
        if u not in g:
            g.add_node(u, kind=str(e.get("source_record_completeness", "stub_reference")))
        if v not in g:
            g.add_node(v, kind="full")
        g.add_edge(u, v, ig=float(e.get("edge_ig_score_attr", 0.0)))

    pos = nx.spring_layout(g, seed=42, k=0.8) if len(g) > 1 else {target_txid: (0.0, 0.0)}
    fig = go.Figure()

    max_ig = max([abs(g[u][v]["ig"]) for u, v in g.edges()] + [1e-6])
    for u, v in g.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        ig_v = g[u][v]["ig"]
        rel = abs(ig_v) / max_ig
        col = "#EF4444" if (rel > 0.5 and ig_v > 0) else ("#38BDF8" if rel > 0.5 else "rgba(148,163,184,0.45)")
        width = 1.4 + 2.6 * rel
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(color=col, width=width),
                hoverinfo="text",
                hovertext=f"{_short_tx(u)} -> {_short_tx(v)} | Edge IG: {ig_v:+.4f}",
                showlegend=False,
            )
        )
        fig.add_annotation(
            x=x1, y=y1, ax=x0, ay=y0,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=2, arrowsize=1.0, arrowwidth=1.2, arrowcolor=col,
        )

    nx_x, nx_y, nx_c, nx_s, nx_lbl, nx_hov = [], [], [], [], [], []
    for n in g.nodes():
        nx_x.append(pos[n][0])
        nx_y.append(pos[n][1])
        kind = g.nodes[n].get("kind", "stub_reference")
        if kind == "target":
            nx_c.append("#38BDF8")
            nx_s.append(22)
            nx_lbl.append("Target")
        elif kind == "full":
            nx_c.append("#22C55E")
            nx_s.append(14)
            nx_lbl.append("")
        else:
            nx_c.append("#64748B")
            nx_s.append(12)
            nx_lbl.append("")
        nx_hov.append(f"{n}<br>Type: {kind}")

    fig.add_trace(
        go.Scatter(
            x=nx_x, y=nx_y, mode="markers+text",
            text=nx_lbl, textposition="top center", textfont=dict(size=11, color="#E2E8F0"),
            marker=dict(size=nx_s, color=nx_c, line=dict(color="#0B1220", width=1.5)),
            hovertext=nx_hov, hoverinfo="text", showlegend=False,
        )
    )
    style_minimal_plotly(fig, title="Đồ thị UTXO nhân quả 2-hop (Xanh dương: Mục tiêu · Xanh lá: Full · Xám: Stub)", height=340)
    fig.update_xaxes(visible=False, autorange=True)
    fig.update_yaxes(visible=False, autorange=True)
    return fig


# =============================================================================
# PAGE 1 — TỔNG QUAN (KPI & SQLite stats only — zero model or Elliptic loads)
# =============================================================================
_OVERVIEW_WINDOWS: Dict[str, int] = {
    "1 giờ": 1,
    "24 giờ": 24,
    "7 ngày": 24 * 7,
}


def render_overview_page(db_path: Optional[Path] = None) -> None:
    target_db = Path(db_path) if db_path is not None else _monitor_cfg.get_active_monitor_db_path()
    svc = get_service_status(target_db)
    state = svc["state"]

    # Header row with real monitoring action button
    h_left, h_right = st.columns([0.76, 0.24], vertical_alignment="bottom")
    with h_left:
        render_page_title(
            "Tổng quan hệ thống",
            "Theo dõi trạng thái giám sát Bitcoin Mainnet và hiệu năng phát hiện bất thường theo thời gian thực.",
        )
    with h_right:
        if state == "RUNNING":
            if st.button("Mở giám sát trực tiếp", width="stretch", key="bg_ov_open_mon"):
                st.session_state["bg_pending_nav"] = "Giám sát trực tiếp"
                st.rerun()
        elif state == "PAUSED":
            if st.button("Tiếp tục giám sát", type="primary", width="stretch", key="bg_ov_resume_mon"):
                from bitcoin_monitor.service import resume_monitoring

                st.toast(resume_monitoring(target_db)["message"])
                st.rerun()
        else:
            if st.button("Bắt đầu giám sát", type="primary", width="stretch", key="bg_ov_start_mon"):
                from bitcoin_monitor.service import start_monitoring_subprocess

                out = start_monitoring_subprocess(
                    db_path=target_db,
                    poll_interval=float(st.session_state.get("sys_poll_interval", 12.0)),
                    confirmation_depth=int(st.session_state.get("sys_conf_depth", 1)),
                    max_queue_size=int(st.session_state.get("sys_max_queue", 5000)),
                )
                st.toast(out["message"])
                st.rerun()

    kpis = {
        "observed_txs": 0, "confirmed_txs": 0, "unconfirmed_txs": 0,
        "scored_txs": 0, "total_alerts": 0, "high_anomaly_alerts": 0, "pending_inference": 0,
    }
    recent_preds: List[Dict[str, Any]] = []
    recent_hbs: List[Dict[str, Any]] = []
    recent_alerts: List[Dict[str, Any]] = []

    # Time range selector for Overview charts (1h / 24h / 7d)
    win_col, cap_col = st.columns([0.36, 0.64], vertical_alignment="center")
    with win_col:
        sel_window = st.radio(
            "Khoảng thời gian",
            list(_OVERVIEW_WINDOWS.keys()),
            index=1,
            horizontal=True,
            label_visibility="collapsed",
            key="bg_ov_time_window",
        )
    hours_back = _OVERVIEW_WINDOWS[sel_window]
    cutoff_iso = (datetime.now(timezone.utc) - timedelta(hours=hours_back)).strftime("%Y-%m-%dT%H:%M:%S")

    if target_db.is_file():
        with MonitoringDatabase(target_db, readonly=True) as db:
            kpis = db.get_dashboard_kpis()
            if db.has_monitoring_tables():
                recent_preds = [
                    dict(r) for r in db.conn.execute(
                        "SELECT graphsage_score, graphsage_percentile, alert_level, scored_at_utc "
                        "FROM anomaly_predictions WHERE scored_at_utc >= ? ORDER BY scored_at_utc DESC LIMIT 1000",
                        (cutoff_iso,),
                    ).fetchall()
                ]
                recent_hbs = [
                    dict(r) for r in db.conn.execute(
                        "SELECT heartbeat_utc, observed_txs, confirmed_txs, scored_txs "
                        "FROM service_heartbeats WHERE heartbeat_utc >= ? ORDER BY id DESC LIMIT 120",
                        (cutoff_iso,),
                    ).fetchall()
                ]
                recent_alerts = db.get_paginated_alerts(limit=5)

    with cap_col:
        st.caption(
            f"Khoảng lọc biểu đồ: **{sel_window}** · Múi giờ: **Asia/Ho_Chi_Minh (UTC+7)** · "
            "Monitoring DB tách biệt với tập huấn luyện cố định (63.832 BTC / 203.769 Elliptic)."
        )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Tổng giao dịch thu thập", f"{kpis['observed_txs']:,}", "Monitoring DB (SQLite)")
    with c2:
        render_kpi_card("Giao dịch đã phân tích", f"{kpis['scored_txs']:,}", f"Hàng đợi: {kpis['pending_inference']:,}", COLORS["accent"])
    with c3:
        render_kpi_card("Cảnh báo bất thường", f"{kpis['total_alerts']:,}", f"Mức cao (>=P99): {kpis['high_anomaly_alerts']:,}", COLORS["warning"] if kpis["total_alerts"] else COLORS["success"])
    with c4:
        render_kpi_card("Chờ xác nhận", f"{kpis['unconfirmed_txs']:,}", "Mempool unconfirmed")
    with c5:
        st_color = COLORS["success"] if state == "RUNNING" else (COLORS["warning"] if state == "PAUSED" else COLORS["muted"])
        render_kpi_card("Trạng thái hệ thống", localize_service_state(state), f"PID: {svc['pid'] or '—'}", st_color)

    col_l, col_r = st.columns(2)
    with col_l:
        if recent_hbs:
            from plotly.subplots import make_subplots

            df_h = pd.DataFrame(recent_hbs[::-1])
            time_fmt = "%H:%M:%S" if hours_back <= 24 else "%d/%m %H:%M"
            df_h["time_vn"] = df_h["heartbeat_utc"].map(lambda t: format_vn_time(t, time_fmt))
            obs_s = pd.to_numeric(df_h["observed_txs"], errors="coerce").fillna(0)
            sc_s = pd.to_numeric(df_h["scored_txs"], errors="coerce").fillna(0)

            if len(df_h) >= 2:
                obs_delta = obs_s.diff().fillna(0).clip(lower=0)
                sc_delta = sc_s.diff().fillna(0).clip(lower=0)
                use_delta = bool((obs_delta.sum() > 0) or (sc_delta.sum() > 0))
            else:
                obs_delta, sc_delta, use_delta = obs_s, sc_s, False

            y_obs = obs_delta if use_delta else obs_s
            y_sc = sc_delta if use_delta else sc_s
            max_obs = float(y_obs.max()) if len(y_obs) else 0.0
            max_sc = float(y_sc.max()) if len(y_sc) else 0.0
            need_dual = bool(max_obs > 0 and max_sc > 0 and (max(max_obs, max_sc) / max(min(max_obs, max_sc), 1e-9) >= 5.0))

            fig_t = make_subplots(specs=[[{"secondary_y": need_dual}]])
            lbl_obs = "Thu thập mới" if use_delta else "Tổng thu thập"
            lbl_sc = "Phân tích mới" if use_delta else "Tổng đã phân tích"
            if use_delta:
                fig_t.add_trace(
                    go.Bar(x=df_h["time_vn"], y=y_obs, name=lbl_obs, marker_color="rgba(56,189,248,0.72)"),
                    secondary_y=False,
                )
                fig_t.add_trace(
                    go.Scatter(x=df_h["time_vn"], y=y_sc, name=lbl_sc, mode="lines+markers", line=dict(color="#22C55E", width=2.2), marker=dict(size=5)),
                    secondary_y=need_dual,
                )
            else:
                fig_t.add_trace(
                    go.Scatter(x=df_h["time_vn"], y=y_obs, name=lbl_obs, mode="lines+markers", line=dict(color="#38BDF8", width=2)),
                    secondary_y=False,
                )
                fig_t.add_trace(
                    go.Scatter(x=df_h["time_vn"], y=y_sc, name=lbl_sc, mode="lines+markers", line=dict(color="#22C55E", width=2)),
                    secondary_y=need_dual,
                )

            chart_title = (
                f"Giao dịch mới thu thập & phân tích ({sel_window} · UTC+7)"
                if use_delta
                else f"Giao dịch thu thập & phân tích ({sel_window} · UTC+7)"
            )
            style_minimal_plotly(fig_t, title=chart_title, height=300, x_title="Thời gian (UTC+7)", y_title=lbl_obs)
            if need_dual:
                fig_t.update_yaxes(title_text=lbl_obs, color="#38BDF8", secondary_y=False)
                fig_t.update_yaxes(title_text=lbl_sc, color="#22C55E", gridcolor="rgba(38,54,77,0.2)", secondary_y=True)
            render_plotly(fig_t)
        else:
            fig_bar = px.bar(
                x=["Thu thập", "Đã xác nhận", "Chờ xác nhận", "Đã phân tích"],
                y=[kpis["observed_txs"], kpis["confirmed_txs"], kpis["unconfirmed_txs"], kpis["scored_txs"]],
                color_discrete_sequence=["#38BDF8"],
            )
            style_minimal_plotly(fig_bar, title=f"Tổng hợp giao dịch giám sát (chưa có heartbeat trong {sel_window})", height=300, y_title="Số giao dịch")
            render_plotly(fig_bar)

    with col_r:
        if recent_preds:
            df_p = pd.DataFrame(recent_preds)
            df_p["level_vi"] = df_p["alert_level"].map(localize_alert_level)
            counts_map = df_p["level_vi"].value_counts().to_dict()
            ordered_rows = [{"Mức bất thường": lvl, "Số lượng": int(counts_map.get(lvl, 0))} for lvl in ALERT_LEVEL_ORDER_VI]
            lvl_counts = pd.DataFrame(ordered_rows)
            fig_d = px.bar(
                lvl_counts,
                x="Mức bất thường",
                y="Số lượng",
                color="Mức bất thường",
                category_orders={"Mức bất thường": ALERT_LEVEL_ORDER_VI},
                color_discrete_map=ALERT_LEVEL_COLOR_VI,
            )
            fig_d.update_layout(showlegend=False)
            style_minimal_plotly(fig_d, title=f"Phân phối mức bất thường ({sel_window} · thấp → cao)", height=300, y_title="Số giao dịch")
            render_plotly(fig_d)
        else:
            st.info(f"Chưa có giao dịch nào được chấm điểm trong khoảng **{sel_window}** gần nhất.")

    # Row 3: At most 5 recent alerts + "Xem tất cả" button
    al_h1, al_h2 = st.columns([0.82, 0.18], vertical_alignment="center")
    with al_h1:
        render_section_title("Cảnh báo bất thường gần đây (tối đa 5 mới nhất)")
    with al_h2:
        if st.button("Xem tất cả →", width="stretch", key="bg_ov_view_all_alerts"):
            st.session_state["bg_pending_nav"] = "Cảnh báo"
            st.rerun()

    if recent_alerts:
        df_a = pd.DataFrame(recent_alerts[:5])
        df_disp = pd.DataFrame({
            "TXID": df_a["txid"].map(_short_tx),
            "Thời gian (UTC+7)": df_a["created_at_utc"].map(format_vn_time),
            "Phân vị (%)": df_a["percentile"].round(2),
            "Mức bất thường": df_a["severity"].map(localize_alert_level),
            "Rà soát": df_a["review_status"].map(localize_review_status),
        })
        st.dataframe(style_severity_dataframe(df_disp, "Mức bất thường"), width="stretch", hide_index=True)
    else:
        st.caption("Chưa ghi nhận cảnh báo vượt ngưỡng Val P95 trong phiên giám sát hiện tại.")


# =============================================================================
# PAGE 2 — PHÂN TÍCH GIAO DỊCH (STRICTLY ISOLATED BITCOIN VS ELLIPTIC MODES)
# =============================================================================
def _sync_tx_mode_before_widget() -> None:
    """Resolve any programmatic mode switch BEFORE the mode radio widget is instantiated."""
    pending_mode = st.session_state.pop("bg_pending_tx_mode", None)
    if st.session_state.pop("jump_to_elliptic_mode", False):
        pending_mode = "Elliptic Research"
    if pending_mode in TX_MODES:
        st.session_state["tx_analysis_mode_radio"] = pending_mode
    elif "tx_analysis_mode_radio" not in st.session_state or st.session_state["tx_analysis_mode_radio"] not in TX_MODES:
        st.session_state["tx_analysis_mode_radio"] = "Bitcoin Mainnet"


def render_transaction_analysis_page(
    data: Any = None,
    transactions: Optional[pd.DataFrame] = None,
    edges: Optional[pd.DataFrame] = None,
    tx_to_node: Optional[Dict[int, int]] = None,
) -> None:
    render_page_title(
        "Phân tích giao dịch",
        "Chấm điểm và giải thích XAI hợp nhất cho Bitcoin Mainnet (không giám sát) và Elliptic Research (có giám sát).",
    )

    _sync_tx_mode_before_widget()
    mode = st.radio(
        "Chế độ phân tích",
        TX_MODES,
        horizontal=True,
        key="tx_analysis_mode_radio",
    )

    if mode == "Bitcoin Mainnet":
        with st.container(key="bg_mode_btc_container"):
            _render_bitcoin_unified_analysis()
    else:
        with st.container(key="bg_mode_ell_container"):
            _render_elliptic_unified_analysis(data=data, transactions=transactions, edges=edges, tx_to_node=tx_to_node)


def _render_bitcoin_unified_analysis() -> None:
    from web.bitcoin_phase6_pages import (
        BTC_INFERENCE_LOCK,
        UNCONFIRMED_DEFERRAL_MSG,
        _load_smoke_sample_txids,
        get_cached_btc_online_explainer,
        get_cached_btc_scorer,
    )

    samples = _load_smoke_sample_txids()
    # Apply pending TXID selection BEFORE the form text_input is instantiated
    pending_tx = st.session_state.pop("bg_btc_pending_txid", None)
    if pending_tx is not None:
        st.session_state["bg_btc_tx_in"] = str(pending_tx)
    elif "bg_btc_tx_in" not in st.session_state:
        st.session_state["bg_btc_tx_in"] = st.session_state.get("selected_btc_xai_txid") or (samples[0] if samples else "")

    with st.form("bg_btc_analysis_form", clear_on_submit=False):
        c_in, c_btn = st.columns([0.78, 0.22], vertical_alignment="bottom")
        with c_in:
            tx_in = st.text_input(
                "Bitcoin Mainnet TXID (64 ký tự hex)",
                key="bg_btc_tx_in",
                placeholder="Dán mã TXID Bitcoin 64 ký tự hex...",
            )
        with c_btn:
            do_run = st.form_submit_button("Phân tích", type="primary", width="stretch")

    if samples:
        s_cols = st.columns(min(3, len(samples)))
        for idx, stx in enumerate(samples[:3]):
            with s_cols[idx]:
                if st.button(f"Mẫu #{idx+1}: {stx[:12]}…", key=f"bg_btc_smp_{idx}", width="stretch"):
                    st.session_state["bg_btc_pending_txid"] = stx
                    st.session_state["selected_btc_xai_txid"] = stx
                    st.session_state["bg_btc_auto_trigger"] = True
                    st.rerun()

    auto_go = st.session_state.pop("bg_btc_auto_trigger", False)
    if do_run or auto_go:
        clean_q = tx_in.strip().lower()
        if not clean_q:
            st.warning("Vui lòng nhập Bitcoin Mainnet TXID (64 ký tự hex) rồi bấm **Phân tích**.")
            return
        from bitcoin_anomaly.inference import (
            CoinbaseCohortRejectedError,
            EssentialFeaturesMissingError,
            UnconfirmedMempoolTxRejectedError,
        )

        try:
            explainer = get_cached_btc_online_explainer()
            used_db_context = False
            db_path = _monitor_cfg.get_active_monitor_db_path()
            if st.session_state.pop("bg_btc_prefer_db_context", False) and db_path.is_file():
                with MonitoringDatabase(db_path, readonly=True) as db_ro:
                    pred_row = db_ro.conn.execute(
                        "SELECT block_height FROM anomaly_predictions WHERE txid = ? ORDER BY scored_at_utc DESC LIMIT 1",
                        (clean_q,),
                    ).fetchone()
                    if pred_row is not None and pred_row["block_height"] is not None:
                        with st.spinner("Đang phân tích và tạo XAI theo đúng ngữ cảnh lưu trữ SQLite..."):
                            with BTC_INFERENCE_LOCK:
                                res = explainer.explain_stored_prediction_from_db(
                                    db_ro, clean_q, cutoff_block_height=int(pred_row["block_height"]), use_cache=True
                                )
                        res["context_source"] = "monitoring_sqlite_exact_match"
                        used_db_context = True

            if not used_db_context:
                with st.spinner("Đang truy vấn Bitcoin Mainnet, chấm điểm bất thường và tính toán XAI..."):
                    with BTC_INFERENCE_LOCK:
                        res = explainer.explain_live_confirmed_txid(
                            clean_q, max_ancestor_fetches=6, include_gnn_attribution=True, use_cache=True
                        )
                res["context_source"] = "live_esplora_api"

            st.session_state["bg_btc_last_xai"] = res
            st.session_state["selected_btc_xai_txid"] = res["txid"]
            st.session_state.pop("bg_btc_last_error", None)
        except UnconfirmedMempoolTxRejectedError:
            st.session_state["bg_btc_last_error"] = ("warning", UNCONFIRMED_DEFERRAL_MSG)
            st.warning(UNCONFIRMED_DEFERRAL_MSG)
            return
        except CoinbaseCohortRejectedError as exc:
            msg = f"Giao dịch Coinbase nằm ngoài phạm vi mô hình chi tiêu UTXO: {exc}"
            st.session_state["bg_btc_last_error"] = ("warning", msg)
            st.warning(msg)
            return
        except (ValueError, EssentialFeaturesMissingError) as exc:
            msg = f"Đầu vào không hợp lệ: {exc}"
            st.session_state["bg_btc_last_error"] = ("error", msg)
            st.error(msg)
            return
        except TimeoutError as exc:
            msg = f"Quá thời gian truy vấn API Bitcoin Mainnet (timeout): {exc}"
            st.session_state["bg_btc_last_error"] = ("error", msg)
            st.error(msg)
            return
        except Exception as exc:
            msg = f"Không thể phân tích TXID: {exc}"
            st.session_state["bg_btc_last_error"] = ("error", msg)
            st.error(msg)
            return

    res = st.session_state.get("bg_btc_last_xai")
    if not res:
        st.caption("Nhập TXID Bitcoin Mainnet đã xác nhận hoặc chọn một mẫu phía trên và bấm **Phân tích**.")
        return

    from bitcoin_monitor.alert_engine import AnomalyAlertEngine

    sage_s = res["scores"]["graphsage_autoencoder"]
    ae = AnomalyAlertEngine()
    cls = ae.classify_score(float(sage_s["raw_score"]))
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Anomaly Score", f"{sage_s['raw_score']:.4f}", "Causal GraphSAGE AE")
    with k2:
        render_kpi_card("Validation Percentile", f"{sage_s['reference_percentile']:.2f}%", "Độ hiếm kỹ thuật (không phải AML)", COLORS["accent"])
    with k3:
        render_kpi_card("Mức cảnh báo", localize_alert_level(cls["alert_level"]), f"Ngưỡng: {cls['threshold_label']} ({cls['threshold_used']:.4f})", _severity_color(cls["alert_level"]))
    with k4:
        render_kpi_card("Trạng thái giao dịch", "Đã xác nhận", f"Block #{res['block_height']:,}", COLORS["success"])

    gnn_x = res.get("graphsage_xai") or {}
    ctx = res["graph_context_coverage"]
    rec_df = pd.DataFrame(res["reconstruction_contributions_26d"]).sort_values("contribution_pct", ascending=False)
    feat_map = dict(zip(rec_df["feature_name"], rec_df["original_feature_value"]))

    g_col, info_col = st.columns([0.62, 0.38])
    with g_col:
        fig_g = _build_btc_2d_graph_figure(res["txid"], gnn_x.get("edge_attributions", []))
        render_plotly(fig_g)
    with info_col:
        with st.container(border=True):
            render_section_title("Thông tin giao dịch")
            st.code(res["txid"], language=None)
            st.markdown(
                f"""
                - **Inputs / Outputs**: `{int(feat_map.get('number_of_inputs', 0))} / {int(feat_map.get('number_of_outputs', 0))}`
                - **Tổng giá trị vào / ra**: `{feat_map.get('total_input_sats', 0)/1e8:.6f} / {feat_map.get('total_output_sats', 0)/1e8:.6f} BTC`
                - **Phí / Tỷ lệ phí**: `{int(feat_map.get('fee_sats', 0)):,} sats` (`{feat_map.get('fee_rate_sat_vb', 0):.2f} sat/vB`)
                - **Kích thước (vSize)**: `{int(feat_map.get('vsize_vb', 0)):,} vB`
                - **Ngữ cảnh 1-hop**: `{ctx['parents_1hop_full']} full` · `{ctx['parents_1hop_stub']} stub`
                - **Isolation Forest / MLP**: `{res['scores']['isolation_forest']['reference_percentile']:.1f}%` / `{res['scores']['mlp_autoencoder']['reference_percentile']:.1f}%`
                """
            )

    render_section_title("Giải thích XAI (Top 5 đặc trưng quan trọng nhất)")
    st.info(res["factual_summary_vi"])

    show_all = st.checkbox("Xem toàn bộ 26 đặc trưng", value=False, key="bg_btc_show_all_feats")
    top_n = 26 if show_all else 5

    x1, x2 = st.columns(2)
    with x1:
        sub_rc = rec_df.iloc[:top_n].iloc[::-1]
        fig_rc = px.bar(sub_rc, x="contribution_pct", y="feature_name", orientation="h", color_discrete_sequence=["#38BDF8"])
        style_minimal_plotly(fig_rc, title=f"Top {top_n} đóng góp phần dư tái tạo (%)", height=260 if not show_all else 520, x_title="% đóng góp")
        render_plotly(fig_rc)

    with x2:
        if "ig_fixed_ref" in gnn_x:
            ig_arr = np.asarray(gnn_x["ig_fixed_ref"], dtype=np.float64)
            fnames = get_cached_btc_scorer().preprocessor.feature_names
            df_ig = pd.DataFrame({"feature_name": fnames, "ig_fixed_ref": ig_arr, "abs_ig": np.abs(ig_arr)}).sort_values("abs_ig", ascending=False).iloc[:top_n].iloc[::-1]
            fig_ig = px.bar(
                df_ig, x="ig_fixed_ref", y="feature_name", orientation="h",
                color=df_ig["ig_fixed_ref"] >= 0,
                color_discrete_map={True: "#EF4444", False: "#38BDF8"},
            )
            fig_ig.update_layout(showlegend=False)
            style_minimal_plotly(fig_ig, title=f"Top {top_n} Integrated Gradients FixedRef", height=260 if not show_all else 520, x_title="IG Attribution")
            render_plotly(fig_ig)

    with st.expander("Thông tin kỹ thuật chi tiết (26 đặc trưng, Causal Edge IG & Độ trễ)", expanded=False):
        lat = res["latency_breakdown_ms"]
        st.caption(
            f"Nguồn ngữ cảnh: `{res.get('context_source', 'live')}` · "
            f"API Latency: `{lat.get('api_network_ms', 0):.1f} ms` · "
            f"Model+XAI: `{lat.get('model_and_xai_only_ms', lat.get('model_and_xai_ms', 0)):.1f} ms` · "
            f"Cache Hit: `{gnn_x.get('cache_hit', False)}`"
        )
        st.dataframe(rec_df[["feature_name", "original_feature_value", "reconstruction_residual", "squared_reconstruction_error", "contribution_pct"]], width="stretch", hide_index=True)
        if gnn_x.get("edge_attributions"):
            st.dataframe(pd.DataFrame(gnn_x["edge_attributions"]), width="stretch", hide_index=True)


def _render_elliptic_unified_analysis(
    data: Any = None,
    transactions: Optional[pd.DataFrame] = None,
    edges: Optional[pd.DataFrame] = None,
    tx_to_node: Optional[Dict[int, int]] = None,
) -> None:
    """Elliptic Research Mode — lazy loads Elliptic runtime ONLY on submit; XAI computed strictly on-demand."""
    from web.elliptic_phase6_service import (
        ELLIPTIC_MODEL_CHOICES,
        generate_on_demand_elliptic_xai,
        load_elliptic_phase6_runtime,
        run_elliptic_live_inference,
    )

    if "bg_ell_tx_in" not in st.session_state:
        st.session_state["bg_ell_tx_in"] = str(st.session_state.get("bg_ell_txid", "355163044"))

    with st.form("bg_ell_analysis_form", clear_on_submit=False):
        c_tx, c_mod, c_btn = st.columns([0.34, 0.44, 0.22], vertical_alignment="bottom")
        with c_tx:
            tx_in = st.text_input("Elliptic Transaction ID (số nguyên)", key="bg_ell_tx_in")
        with c_mod:
            model_sel = st.selectbox("Mô hình đóng băng (Seed 42 · 165 NoTS)", ELLIPTIC_MODEL_CHOICES, key="bg_ell_model_sel")
        with c_btn:
            do_run = st.form_submit_button("Phân tích", type="primary", width="stretch")

    if do_run:
        try:
            tx_int = int(tx_in.strip())
            with st.spinner("Đang tải mô hình Elliptic đóng băng (cached) và chạy inference..."):
                rt = load_elliptic_phase6_runtime()
                inf = run_elliptic_live_inference(rt, tx_int, model_choice=model_sel)
            # Clear stale XAI if TXID changed so results of another TXID are NEVER shown
            prev_xai = st.session_state.get("bg_ell_last_xai")
            if prev_xai and int(prev_xai.get("tx_id", -1)) != tx_int:
                st.session_state.pop("bg_ell_last_xai", None)
            st.session_state["bg_ell_last_inf"] = inf
            st.session_state["bg_ell_txid"] = str(tx_int)
        except Exception as exc:
            st.error(f"Không thể phân tích Elliptic TXID: {exc}")
            return

    inf = st.session_state.get("bg_ell_last_inf")
    if not inf:
        st.caption(
            "Nhập mã **Elliptic Transaction ID** (ví dụ: `355163044`, `232431890`), chọn mô hình đóng băng và bấm **Phân tích**. "
            "Tài nguyên Elliptic (203.769 nút) chỉ được tải khi bạn thực sự chạy phân tích."
        )
        return

    comp = inf["components"]
    gt_disp = (
        "Ẩn nhãn Test (steps 35–49)"
        if inf["split"] == "Historical Test (35–49)"
        else ("Unknown (không phải Licit)" if inf["is_unknown_ground_truth"] else inf["ground_truth_status"])
    )
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Xác suất Illicit", f"{inf['active_probability']:.4f}", f"Ngưỡng Val: {inf['active_threshold']:.2f}", _severity_color(inf["predicted_class"]))
    with k2:
        render_kpi_card("Dự đoán mô hình", inf["predicted_class"], f"{inf['selected_model'].split('(')[0].strip()}", _severity_color(inf["predicted_class"]))
    with k3:
        render_kpi_card("Thành phần (RF/XGB/SAGE)", f"{comp['p_rf']:.2f} / {comp['p_xgb']:.2f} / {comp['p_sage']:.2f}", f"Tri-Fusion: {comp['p_tri_fusion']:.4f}", COLORS["accent"])
    with k4:
        render_kpi_card("Split & Nhãn gốc", inf["split"], gt_disp)

    # Reuse already-cached Elliptic runtime/dataset (never reloads CSV)
    rt = load_elliptic_phase6_runtime()
    data_ref = data if data is not None else rt["data"]
    tx_ref = transactions if transactions is not None else rt["transactions"]
    ed_ref = edges if edges is not None else rt["edges"]
    map_ref = tx_to_node if tx_to_node is not None else rt["tx_to_node"]

    col_g, col_f = st.columns([0.58, 0.42])
    with col_g:
        import networkx as nx
        from web.graph_service import extract_subgraph_nodes

        nid, sub_nodes, _, _, _, _ = extract_subgraph_nodes(inf["tx_id"], ed_ref, map_ref, max_hops=2, max_nodes=40)
        sub_ed = ed_ref[ed_ref["txId1"].isin(sub_nodes) & ed_ref["txId2"].isin(sub_nodes)]
        g = nx.DiGraph()
        for n in sub_nodes:
            g.add_node(int(n))
        for _, er in sub_ed.iterrows():
            g.add_edge(int(er["txId1"]), int(er["txId2"]))
        pos = nx.spring_layout(g, seed=42)
        ex, ey = [], []
        for u, v in g.edges():
            ex.extend([pos[u][0], pos[v][0], None])
            ey.extend([pos[u][1], pos[v][1], None])
        nx_x = [pos[n][0] for n in g.nodes()]
        nx_y = [pos[n][1] for n in g.nodes()]
        nx_c = ["#38BDF8" if n == nid else ("#EF4444" if int(data_ref.y[n].item()) == 1 else ("#22C55E" if int(data_ref.y[n].item()) == 0 else "#64748B")) for n in g.nodes()]
        fig_e = go.Figure()
        fig_e.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="rgba(148,163,184,0.4)", width=1.2), hoverinfo="none", showlegend=False))
        fig_e.add_trace(go.Scatter(x=nx_x, y=nx_y, mode="markers", marker=dict(size=[18 if n == nid else 10 for n in g.nodes()], color=nx_c), hovertext=[f"TX #{int(tx_ref.iloc[n]['txId'])}" for n in g.nodes()], hoverinfo="text", showlegend=False))
        style_minimal_plotly(fig_e, title=f"Đồ thị lân cận Elliptic TX #{inf['tx_id']} ({len(sub_nodes)} nút)", height=320)
        fig_e.update_xaxes(visible=False)
        fig_e.update_yaxes(visible=False)
        render_plotly(fig_e)

    with col_f:
        tri_w = comp["tri_weights"]
        df_comp = pd.DataFrame({
            "Thành phần": ["0.30 × RF", "0.50 × XGB", "0.20 × BiDir-SAGE"],
            "Đóng góp": [tri_w["w_rf"] * comp["p_rf"], tri_w["w_xgb"] * comp["p_xgb"], tri_w["w_sage"] * comp["p_sage"]],
        })
        fig_c = px.bar(df_comp, x="Đóng góp", y="Thành phần", orientation="h", color_discrete_sequence=["#38BDF8"])
        fig_c.add_vline(x=comp["tri_threshold"], line_dash="dash", line_color="#EF4444")
        style_minimal_plotly(fig_c, title="Phân rã xác suất Tri-Fusion (ngưỡng 0.42)", height=320, x_title="Xác suất đóng góp")
        render_plotly(fig_c)

    # On-demand Phase 5 XAI (only computes when explicitly requested by user)
    render_section_title("Giải thích Phase 5 XAI (Đơn vị tách biệt — không trộn SHAP và IG)")
    xai = st.session_state.get("bg_ell_last_xai")
    xai_matches_tx = xai is not None and int(xai.get("tx_id", -1)) == int(inf["tx_id"])

    if not xai_matches_tx:
        if st.button("Tạo giải thích Phase 5 XAI (TreeSHAP + Directional Edge IG)", type="primary", key="bg_ell_compute_xai_btn"):
            with st.spinner("Đang tính toán RF/XGB TreeSHAP và BiDir-GraphSAGE Directional Edge IG..."):
                xai = generate_on_demand_elliptic_xai(rt, int(inf["tx_id"]), ig_steps=32)
            st.session_state["bg_ell_last_xai"] = xai
            xai_matches_tx = True
        else:
            st.caption("Bấm nút phía trên để tính giải thích XAI chi tiết cho giao dịch hiện tại (có bộ nhớ đệm đĩa).")
            return

    if xai_matches_tx and xai is not None:
        show_all_e = st.checkbox("Xem Top 20 đặc trưng ẩn danh (f_0..f_164)", value=False, key="bg_ell_show_all")
        k_show = 20 if show_all_e else 5
        fnames = [f"f_{i}" for i in range(165)]
        tab_sv = np.asarray(xai["tab_weighted_shap"], dtype=np.float64)
        sage_ig = np.asarray(xai["ig_feat_sage"], dtype=np.float64)

        x1, x2 = st.columns(2)
        with x1:
            idx_t = np.argsort(np.abs(tab_sv))[::-1][:k_show][::-1]
            df_t = pd.DataFrame({"Feature": [fnames[i] for i in idx_t], "SHAP": tab_sv[idx_t]})
            fig_t = px.bar(df_t, x="SHAP", y="Feature", orientation="h", color=df_t["SHAP"] >= 0, color_discrete_map={True: "#EF4444", False: "#38BDF8"})
            fig_t.update_layout(showlegend=False)
            style_minimal_plotly(fig_t, title=f"Top {k_show} Weighted Tabular SHAP (RF+XGB · 80%)", height=260 if not show_all_e else 460)
            render_plotly(fig_t)
        with x2:
            idx_g = np.argsort(np.abs(sage_ig))[::-1][:k_show][::-1]
            df_g = pd.DataFrame({"Feature": [fnames[i] for i in idx_g], "IG": sage_ig[idx_g]})
            fig_g = px.bar(df_g, x="IG", y="Feature", orientation="h", color=df_g["IG"] >= 0, color_discrete_map={True: "#F59E0B", False: "#38BDF8"})
            fig_g.update_layout(showlegend=False)
            style_minimal_plotly(fig_g, title=f"Top {k_show} BiDir-GraphSAGE Feature IG (20%)", height=260 if not show_all_e else 460)
            render_plotly(fig_g)

        with st.expander("Thông tin kỹ thuật & Directional Edge IG (Giải thích cạnh chính thức)", expanded=False):
            st.caption(
                f"Bundle: `{inf['active_bundle_id']}` · RF additivity err: `{xai['rf_additivity_err']:.2e}` · "
                f"XGB additivity err: `{xai['xgb_additivity_err']:.2e}` · Cache Hit: `{xai['cache_hit']}` · "
                "Cạnh ngược (`rev`) chỉ là hướng truyền tin trong lớp `conv_rev`, không phải giao dịch Bitcoin ngược chiều."
            )
            if xai.get("directional_edges"):
                df_ed = pd.DataFrame(xai["directional_edges"]).sort_values("ig_agg_abs_prob_attr", ascending=False).head(15)
                st.dataframe(df_ed[["original_utxo_source_txid", "original_utxo_target_txid", "ig_fwd_prob_attr", "ig_rev_prob_attr", "ig_agg_abs_prob_attr"]], width="stretch", hide_index=True)
            else:
                st.caption("Nút mục tiêu không có cạnh truyền tin 2-hop.")


# =============================================================================
# PAGE 3 — GIÁM SÁT TRỰC TIẾP (PARTIAL RERUN VIA @st.fragment)
# =============================================================================
def _render_monitoring_live_body(target_db: Path) -> None:
    svc = get_service_status(target_db)
    state = svc["state"]

    with st.container(border=True):
        s_col, b_col = st.columns([0.55, 0.45], vertical_alignment="center")
        with s_col:
            tone = "success" if state == "RUNNING" else ("warning" if state == "PAUSED" else ("critical" if state == "ERROR" else "muted"))
            st.markdown(
                f"{render_status_badge(localize_service_state(state), tone)} &nbsp; "
                f"<span style='color:#94A3B8;font-size:13px'>PID: <b>{svc['pid'] or '—'}</b> · Nhịp tim gần nhất: <b>{svc['heartbeat_age_seconds'] if svc['heartbeat_age_seconds'] is not None else '—'} giây</b></span>",
                unsafe_allow_html=True,
            )
        with b_col:
            if state == "RUNNING":
                bc1, bc2, bc3 = st.columns(3)
                with bc1:
                    if st.button("Tạm dừng", width="stretch", key="bg_mon_pause"):
                        from bitcoin_monitor.service import pause_monitoring
                        st.toast(pause_monitoring(target_db)["message"])
                        st.rerun(scope="fragment")
                with bc2:
                    if st.button("Dừng", width="stretch", key="bg_mon_stop"):
                        from bitcoin_monitor.service import stop_monitoring
                        st.toast(stop_monitoring(target_db)["message"])
                        st.rerun(scope="fragment")
                with bc3:
                    if st.button("Làm mới", width="stretch", key="bg_mon_ref"):
                        st.rerun(scope="fragment")
            elif state == "PAUSED":
                bc1, bc2, bc3 = st.columns(3)
                with bc1:
                    if st.button("Tiếp tục", type="primary", width="stretch", key="bg_mon_res"):
                        from bitcoin_monitor.service import resume_monitoring
                        st.toast(resume_monitoring(target_db)["message"])
                        st.rerun(scope="fragment")
                with bc2:
                    if st.button("Dừng", width="stretch", key="bg_mon_stop2"):
                        from bitcoin_monitor.service import stop_monitoring
                        st.toast(stop_monitoring(target_db)["message"])
                        st.rerun(scope="fragment")
                with bc3:
                    if st.button("Làm mới", width="stretch", key="bg_mon_ref2"):
                        st.rerun(scope="fragment")
            else:
                bc1, bc2 = st.columns(2)
                with bc1:
                    if st.button("Bắt đầu giám sát", type="primary", width="stretch", key="bg_mon_start"):
                        from bitcoin_monitor.service import start_monitoring_subprocess
                        out = start_monitoring_subprocess(
                            db_path=target_db,
                            poll_interval=float(st.session_state.get("sys_poll_interval", 12.0)),
                            confirmation_depth=int(st.session_state.get("sys_conf_depth", 1)),
                            max_queue_size=int(st.session_state.get("sys_max_queue", 5000)),
                        )
                        st.toast(out["message"])
                        st.rerun(scope="fragment")
                with bc2:
                    if st.button("Làm mới", width="stretch", key="bg_mon_ref3"):
                        st.rerun(scope="fragment")

    if not target_db.is_file():
        st.info("Chưa có cơ sở dữ liệu giám sát. Bấm **Bắt đầu giám sát** để bắt đầu thu thập.")
        return

    with MonitoringDatabase(target_db, readonly=True) as db:
        kpis = db.get_dashboard_kpis()
        has_mon = db.has_monitoring_tables()
        hbs = [dict(r) for r in db.conn.execute("SELECT heartbeat_utc, scored_txs, pending_jobs, alerts_count FROM service_heartbeats ORDER BY id DESC LIMIT 60").fetchall()] if has_mon else []
        tx_rows, total_txs = db.get_paginated_live_transactions(page=int(st.session_state.get("bg_mon_page", 1)), page_size=20)
        recent_blocks = [dict(r) for r in db.conn.execute("SELECT block_height, block_hash, tx_count, in_best_chain, collected_at_utc FROM blocks ORDER BY block_height DESC LIMIT 8").fetchall()]
        recent_errors = [dict(r) for r in db.conn.execute("SELECT collector_name, error_type, error_message, occurred_at_utc FROM collection_errors ORDER BY id DESC LIMIT 10").fetchall()]

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Đã thu thập", f"{kpis['observed_txs']:,}", "Giao dịch đầy đủ")
    with c2:
        render_kpi_card("Đã xác nhận", f"{kpis['confirmed_txs']:,}", f"Chờ xác nhận: {kpis['unconfirmed_txs']:,}", COLORS["success"])
    with c3:
        render_kpi_card("Đã phân tích", f"{kpis['scored_txs']:,}", "GraphSAGE AE đóng băng", COLORS["accent"])
    with c4:
        render_kpi_card("Đang chờ xử lý", f"{kpis['pending_inference']:,}", f"Lỗi: {kpis['failed_inference']:,}")
    with c5:
        render_kpi_card("Cảnh báo", f"{kpis['total_alerts']:,}", f"Mức cao: {kpis['high_anomaly_alerts']:,}", COLORS["warning"] if kpis["total_alerts"] else COLORS["success"])

    ch1, ch2, ch3 = st.columns(3)
    if hbs:
        df_h = pd.DataFrame(hbs[::-1])
        df_h["time_vn"] = df_h["heartbeat_utc"].map(lambda t: format_vn_time(t, "%H:%M:%S"))
        with ch1:
            fig1 = px.line(df_h, x="time_vn", y="scored_txs", color_discrete_sequence=["#38BDF8"])
            style_minimal_plotly(fig1, title="Lưu lượng đã phân tích (UTC+7)", height=240, y_title="Số giao dịch")
            render_plotly(fig1)
        with ch2:
            fig2 = px.line(df_h, x="time_vn", y="alerts_count", color_discrete_sequence=["#F59E0B"])
            style_minimal_plotly(fig2, title="Cảnh báo theo thời gian (UTC+7)", height=240, y_title="Số cảnh báo")
            render_plotly(fig2)
        with ch3:
            fig3 = px.area(df_h, x="time_vn", y="pending_jobs", color_discrete_sequence=["#22C55E"])
            style_minimal_plotly(fig3, title="Hàng đợi chờ xử lý (UTC+7)", height=240, y_title="Số tác vụ")
            render_plotly(fig3)
    else:
        with ch1:
            fig_c = px.bar(x=["Đã thu thập", "Đã xác nhận", "Đã phân tích"], y=[kpis["observed_txs"], kpis["confirmed_txs"], kpis["scored_txs"]], color_discrete_sequence=["#38BDF8"])
            style_minimal_plotly(fig_c, title="Tiến độ thu thập & chấm điểm", height=240, y_title="Số giao dịch")
            render_plotly(fig_c)

    render_section_title(f"Giao dịch giám sát gần nhất ({total_txs:,} giao dịch)")
    if tx_rows:
        df_raw = pd.DataFrame(tx_rows)
        df_compact = pd.DataFrame({
            "TXID rút gọn": df_raw["txid"].map(_short_tx),
            "Thời gian (UTC+7)": df_raw["observed_time"].map(format_vn_time),
            "Trạng thái": df_raw["status"].map(localize_tx_status),
            "Phân vị bất thường": df_raw["anomaly_percentile"].map(lambda v: f"{float(v):.2f}%" if pd.notna(v) else "—"),
            "Mức cảnh báo": df_raw["alert_level"].map(localize_alert_level),
        })
        st.dataframe(style_severity_dataframe(df_compact, "Mức cảnh báo"), width="stretch", hide_index=True)

    with st.expander("Chi tiết giao dịch, khối mới nhất & nhật ký lỗi API", expanded=False):
        if tx_rows:
            st.dataframe(pd.DataFrame(tx_rows)[["txid", "block_height", "fee_sats", "anomaly_score", "explanation_status"]], width="stretch", hide_index=True)
        if recent_blocks:
            df_blk = pd.DataFrame(recent_blocks)
            df_blk["collected_at_vn"] = df_blk["collected_at_utc"].map(format_vn_time)
            st.dataframe(df_blk[["block_height", "block_hash", "tx_count", "in_best_chain", "collected_at_vn"]], width="stretch", hide_index=True)
        if recent_errors:
            df_err = pd.DataFrame(recent_errors)
            df_err["occurred_at_vn"] = df_err["occurred_at_utc"].map(format_vn_time)
            st.dataframe(df_err[["collector_name", "error_type", "error_message", "occurred_at_vn"]], width="stretch", hide_index=True)


@st.fragment(run_every="10s")
def _monitoring_fragment_auto(target_db: Path) -> None:
    _render_monitoring_live_body(target_db)


@st.fragment
def _monitoring_fragment_manual(target_db: Path) -> None:
    _render_monitoring_live_body(target_db)


def render_live_monitoring_page(db_path: Optional[Path] = None) -> None:
    target_db = Path(db_path) if db_path is not None else _monitor_cfg.get_active_monitor_db_path()
    c_title, c_tog = st.columns([0.76, 0.24], vertical_alignment="bottom")
    with c_title:
        render_page_title(
            "Giám sát trực tiếp",
            "Thu thập liên tục giao dịch Bitcoin Mainnet và tự động chấm điểm bất thường qua tiến trình nền độc lập.",
        )
    with c_tog:
        auto_refresh = st.toggle(
            "Tự động cập nhật (10s)",
            value=False,
            key="bg_mon_auto_refresh_toggle",
            help="Chỉ cập nhật cục bộ khu vực giám sát (st.fragment), tự động dừng khi rời trang.",
        )

    if auto_refresh:
        _monitoring_fragment_auto(target_db)
    else:
        _monitoring_fragment_manual(target_db)


# =============================================================================
# PAGE 4 — CẢNH BÁO (Queries alerts table only — zero model loads)
# =============================================================================
def render_alerts_page(db_path: Optional[Path] = None) -> None:
    target_db = Path(db_path) if db_path is not None else _monitor_cfg.get_active_monitor_db_path()
    render_page_title(
        "Cảnh báo bất thường",
        "Danh sách giao dịch vượt ngưỡng phân vị Validation đóng băng (P95 / P99 / P99.5). Không phải xác nhận rửa tiền.",
    )

    if not target_db.is_file():
        st.info("Chưa có dữ liệu cảnh báo trong Monitoring DB.")
        return

    f1, f2, f3 = st.columns([0.3, 0.3, 0.4])
    with f1:
        sev = st.selectbox(
            "Mức bất thường",
            ["ALL", "Elevated anomaly", "High anomaly", "Very high anomaly"],
            format_func=localize_alert_level,
            key="bg_al_sev",
        )
    with f2:
        rev = st.selectbox(
            "Trạng thái rà soát",
            ["ALL", "UNREVIEWED", "ACKNOWLEDGED", "DISMISSED"],
            format_func=localize_review_status,
            key="bg_al_rev",
        )
    with f3:
        q = st.text_input("Tìm theo TXID", value="", key="bg_al_q")

    with MonitoringDatabase(target_db, readonly=True) as db:
        alerts = db.get_paginated_alerts(severity_filter=sev, review_filter=rev, search_txid=q, limit=100)

    if not alerts:
        st.caption("Không có cảnh báo nào khớp bộ lọc hiện tại.")
        return

    df_al = pd.DataFrame(alerts)
    df_view = pd.DataFrame({
        "TXID": df_al["txid"].map(_short_tx),
        "Thời gian (UTC+7)": df_al["created_at_utc"].map(format_vn_time),
        "Phân vị (%)": df_al["percentile"].map(lambda x: f"{float(x):.2f}%"),
        "Mức bất thường": df_al["severity"].map(localize_alert_level),
        "Trạng thái rà soát": df_al["review_status"].map(localize_review_status),
    })
    st.dataframe(style_severity_dataframe(df_view, "Mức bất thường"), width="stretch", hide_index=True)

    with st.container(border=True):
        sel_idx = st.selectbox(
            "Chọn cảnh báo để xem chi tiết & mở XAI",
            range(len(df_al)),
            format_func=lambda i: f"{df_al.iloc[i]['alert_id']} · {_short_tx(df_al.iloc[i]['txid'])} · {localize_alert_level(df_al.iloc[i]['severity'])} ({df_al.iloc[i]['percentile']:.2f}%)",
            key="bg_al_pick",
        )
        row = df_al.iloc[int(sel_idx)]
        tone = "critical" if "Very high" in str(row["severity"]) else ("warning" if "High" in str(row["severity"]) else "accent")
        st.markdown(
            f"{render_status_badge(localize_alert_level(row['severity']), tone)} &nbsp; "
            f"`{row['txid']}` · Điểm bất thường: **{float(row['raw_score']):.4f}** (ngưỡng `{float(row['threshold_value']):.4f}`)",
            unsafe_allow_html=True,
        )
        c_b1, c_b2, c_b3 = st.columns(3)
        with c_b1:
            if st.button("Xem XAI cho giao dịch này", type="primary", width="stretch", key="bg_al_xai_btn"):
                st.session_state["bg_btc_pending_txid"] = str(row["txid"])
                st.session_state["selected_btc_xai_txid"] = str(row["txid"])
                st.session_state["bg_btc_prefer_db_context"] = True
                st.session_state["bg_btc_auto_trigger"] = True
                st.session_state["bg_pending_tx_mode"] = "Bitcoin Mainnet"
                st.session_state["bg_pending_nav"] = "Phân tích giao dịch"
                st.rerun()
        with c_b2:
            if st.button("Xác nhận rà soát", width="stretch", key="bg_al_ack"):
                from bitcoin_monitor.alert_engine import AnomalyAlertEngine
                with MonitoringDatabase(target_db, readonly=False) as db_w:
                    AnomalyAlertEngine.update_alert_review(db_w, str(row["alert_id"]), "ACKNOWLEDGED", "Reviewed via BlockGuard AI")
                st.toast("Đã ghi nhận trạng thái rà soát kỹ thuật.")
                st.rerun()
        with c_b3:
            if st.button("Bỏ qua", width="stretch", key="bg_al_dis"):
                from bitcoin_monitor.alert_engine import AnomalyAlertEngine
                with MonitoringDatabase(target_db, readonly=False) as db_w:
                    AnomalyAlertEngine.update_alert_review(db_w, str(row["alert_id"]), "DISMISSED", "Dismissed via BlockGuard AI")
                st.toast("Đã ẩn cảnh báo khỏi danh sách chưa rà soát.")
                st.rerun()
