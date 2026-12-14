# -*- coding: utf-8 -*-
"""BlockGuard AI — Network, Research & Settings Pages 5–7 (`ui_pages_research.py`).

5. Mạng lưới giao dịch (`render_network_page`) — 2D directed default, optional 3D, auto-fit, lazy Elliptic load
6. Nghiên cứu mô hình (`render_model_research_page`) — 5 lazy sections (only active section executes)
7. Cài đặt (`render_settings_page`) — Lightweight cached integrity checks + Advanced Settings expander
"""
from __future__ import annotations

from pathlib import Path
import platform
import sys
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from bitcoin_monitor.service_state import get_current_process_rss_mb, get_service_status
from web import bitcoin_monitor_page as _monitor_cfg
from web.data_service import get_runtime_load_counters, increment_load_counter
from web.ui_theme import (
    ALERT_LEVEL_COLOR_VI,
    COLORS,
    localize_alert_level,
    localize_service_state,
    render_kpi_card,
    render_page_title,
    render_plotly,
    style_minimal_plotly,
)

ROOT = Path(__file__).resolve().parents[1]
FINAL_XAI_ROOT = ROOT / "results" / "final_xai"


def _format_bytes(n: int) -> str:
    if n >= 1024 ** 3:
        return f"{n / (1024 ** 3):.2f} GB"
    if n >= 1024 ** 2:
        return f"{n / (1024 ** 2):.2f} MB"
    if n >= 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n} B"


@st.cache_resource(show_spinner=False)
def _get_cached_legacy_xai_index(root_str: str):
    from streamlit_xai_backend import load_full_dataset_xai_index

    increment_load_counter("legacy_xai_index")
    return load_full_dataset_xai_index(Path(root_str))


# =============================================================================
# PAGE 5 — MẠNG LƯỚI GIAO DỊCH (3 SCOPE MODES × 2D/3D INTERACTIVE PLOTLY)
# =============================================================================
_NET_VIEW_MODES = [
    "Cục bộ quanh giao dịch (2-hop)",
    "Toàn cảnh theo Khối / Bước thời gian",
    "Bản đồ Cụm bất thường (Global Anomaly Map)",
]

_NET_DIM_MODES = [
    "2D (Mặt phẳng)",
    "3D (Không gian xoay 360°)",
]


def _short_tx_net(txid: Any) -> str:
    s = str(txid)
    return f"{s[:10]}…{s[-6:]}" if len(s) > 20 else s


def _render_network_kpis(g: Any, max_nodes: int, edge_sub: str = "Cạnh UTXO có hướng thực tế") -> None:
    import networkx as nx

    n_nodes = g.number_of_nodes()
    n_edges = g.number_of_edges()
    n_comps = nx.number_weakly_connected_components(g) if n_nodes > 0 else 0
    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Số nút hiển thị", f"{n_nodes:,}", f"Giới hạn tối đa: {max_nodes:,} nút", COLORS["accent"])
    with k2:
        render_kpi_card("Số cạnh liên kết", f"{n_edges:,}", edge_sub, COLORS["success"])
    with k3:
        render_kpi_card(
            "Số cụm liên thông",
            f"{n_comps:,}",
            "Connected Components",
            COLORS["warning"] if n_comps else COLORS["muted"],
        )


def _build_network_figure_2d(
    g: Any,
    node_meta: Dict[Any, Dict[str, Any]],
    title: str,
    highlight_edges: Optional[set] = None,
    height: int = 560,
) -> go.Figure:
    """Fast, crisp 2D Plotly graph supporting normal + highlighted XAI/target edges."""
    import networkx as nx

    n_nodes = max(len(g), 1)
    iters = 45 if n_nodes <= 80 else (35 if n_nodes <= 200 else 25)
    pos = nx.spring_layout(g, seed=42, k=1.45 / max(np.sqrt(n_nodes), 1.0), iterations=iters)
    hl = highlight_edges or set()

    ex_n, ey_n, ex_h, ey_h = [], [], [], []
    for u, v in g.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        if (u, v) in hl:
            ex_h.extend([x0, x1, None])
            ey_h.extend([y0, y1, None])
        else:
            ex_n.extend([x0, x1, None])
            ey_n.extend([y0, y1, None])

    fig = go.Figure()
    if ex_n:
        fig.add_trace(
            go.Scatter(
                x=ex_n, y=ey_n, mode="lines",
                line=dict(color="rgba(148,163,184,0.34)", width=1.15),
                hoverinfo="none", showlegend=False,
            )
        )
    if ex_h:
        fig.add_trace(
            go.Scatter(
                x=ex_h, y=ey_h, mode="lines",
                name="Cạnh trọng yếu (XAI / Mục tiêu)",
                line=dict(color="#F97316", width=2.8),
                hoverinfo="none",
            )
        )

    groups: Dict[str, Dict[str, Any]] = {}
    for n in g.nodes():
        meta = node_meta.get(n, {})
        grp = str(meta.get("group", "Stub (chỉ cấu trúc cạnh)"))
        col = str(meta.get("color", "#94A3B8"))
        if grp not in groups:
            groups[grp] = {"x": [], "y": [], "size": [], "hover": [], "color": col, "border": meta.get("border", "#0B1220")}
        deg = int(g.degree(n))
        in_d = int(g.in_degree(n))
        out_d = int(g.out_degree(n))
        groups[grp]["x"].append(pos[n][0])
        groups[grp]["y"].append(pos[n][1])
        base_sz = int(meta.get("size", 10))
        groups[grp]["size"].append(min(base_sz + min(deg, 10), 24))
        extra = meta.get("hover_extra", "")
        groups[grp]["hover"].append(
            f"<b>TX:</b> {n}<br>{extra}<b>Kết nối:</b> {deg} (in: {in_d} · out: {out_d})"
        )

    for grp_name, gd in groups.items():
        fig.add_trace(
            go.Scatter(
                x=gd["x"], y=gd["y"], mode="markers",
                name=f"{grp_name} ({len(gd['x'])})",
                marker=dict(
                    size=gd["size"],
                    color=gd["color"],
                    line=dict(color=gd["border"], width=1.2),
                    opacity=0.94,
                ),
                hovertext=gd["hover"], hoverinfo="text",
            )
        )

    style_minimal_plotly(fig, title=title, height=height)
    fig.update_layout(
        legend=dict(
            orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0,
            bgcolor="rgba(13,22,36,0.75)", font=dict(size=11, color="#E2E8F0"),
        )
    )
    fig.update_xaxes(visible=False, autorange=True)
    fig.update_yaxes(visible=False, autorange=True)
    return fig


def _build_network_figure_3d(
    g: Any,
    node_meta: Dict[Any, Dict[str, Any]],
    title: str,
    highlight_edges: Optional[set] = None,
    height: int = 620,
) -> go.Figure:
    """Interactive 3D Plotly Scatter3d graph with clean #0e1117 dark space & adaptive spring layout."""
    import networkx as nx

    n_nodes = max(len(g), 1)
    iters = 45 if n_nodes <= 80 else (30 if n_nodes <= 200 else 20)
    pos = nx.spring_layout(g, dim=3, seed=42, iterations=iters) if n_nodes > 1 else {list(g.nodes())[0]: (0.0, 0.0, 0.0)}
    hl = highlight_edges or set()

    ex_n, ey_n, ez_n = [], [], []
    ex_h, ey_h, ez_h = [], [], []
    for u, v in g.edges():
        x0, y0, z0 = pos[u]
        x1, y1, z1 = pos[v]
        if (u, v) in hl:
            ex_h.extend([x0, x1, None])
            ey_h.extend([y0, y1, None])
            ez_h.extend([z0, z1, None])
        else:
            ex_n.extend([x0, x1, None])
            ey_n.extend([y0, y1, None])
            ez_n.extend([z0, z1, None])

    fig = go.Figure()
    if ex_n:
        fig.add_trace(
            go.Scatter3d(
                x=ex_n, y=ey_n, z=ez_n,
                mode="lines",
                line=dict(color="rgba(148,163,184,0.35)", width=1.8),
                hoverinfo="none",
                showlegend=False,
            )
        )
    if ex_h:
        fig.add_trace(
            go.Scatter3d(
                x=ex_h, y=ey_h, z=ez_h,
                mode="lines",
                name="Cạnh trọng yếu (XAI / Mục tiêu)",
                line=dict(color="#F97316", width=4.2),
                hoverinfo="none",
            )
        )

    groups: Dict[str, Dict[str, Any]] = {}
    for n in g.nodes():
        meta = node_meta.get(n, {})
        grp = str(meta.get("group", "Stub (chỉ cấu trúc cạnh)"))
        col = str(meta.get("color", "#94A3B8"))
        if grp not in groups:
            groups[grp] = {"x": [], "y": [], "z": [], "size": [], "hover": [], "color": col, "border": meta.get("border", "#0e1117")}
        deg = int(g.degree(n))
        in_d = int(g.in_degree(n))
        out_d = int(g.out_degree(n))
        x, y, z = pos[n]
        groups[grp]["x"].append(x)
        groups[grp]["y"].append(y)
        groups[grp]["z"].append(z)
        base_sz = max(int(meta.get("size", 8)) - 2, 5)
        groups[grp]["size"].append(min(base_sz + min(deg // 2, 7), 16))
        extra = meta.get("hover_extra", "")
        groups[grp]["hover"].append(
            f"<b>TX:</b> {n}<br>{extra}<b>Kết nối:</b> {deg} (in: {in_d} · out: {out_d})"
        )

    for grp_name, gd in groups.items():
        fig.add_trace(
            go.Scatter3d(
                x=gd["x"], y=gd["y"], z=gd["z"],
                mode="markers",
                name=f"{grp_name} ({len(gd['x'])})",
                marker=dict(
                    size=gd["size"],
                    color=gd["color"],
                    line=dict(color=gd["border"], width=0.8),
                    opacity=0.95,
                ),
                hovertext=gd["hover"],
                hoverinfo="text",
            )
        )

    hidden_axis = dict(
        showgrid=False,
        zeroline=False,
        showticklabels=False,
        showbackground=False,
        showspikes=False,
        title="",
    )
    fig.update_layout(
        title=dict(text=str(title), font=dict(size=14, color="#E2E8F0"), x=0.01),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        height=int(height),
        margin=dict(l=8, r=8, t=44, b=8),
        scene=dict(
            bgcolor="#0e1117",
            xaxis=hidden_axis,
            yaxis=hidden_axis,
            zaxis=hidden_axis,
            dragmode="orbit",
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01,
            bgcolor="rgba(14,17,23,0.82)", font=dict(size=11, color="#E2E8F0"),
        ),
    )
    return fig


def _render_graph_2d_or_3d(
    g: Any,
    node_meta: Dict[Any, Dict[str, Any]],
    title: str,
    use_3d: bool,
    highlight_edges: Optional[set] = None,
) -> None:
    if use_3d:
        fig = _build_network_figure_3d(g, node_meta, title=f"{title} [3D]", highlight_edges=highlight_edges, height=620)
    else:
        fig = _build_network_figure_2d(g, node_meta, title=title, highlight_edges=highlight_edges, height=560)
    render_plotly(fig)


def _btc_node_visual_meta(
    txid: str,
    completeness: str,
    pred: Optional[Dict[str, Any]],
    *,
    is_target: bool = False,
) -> Dict[str, Any]:
    if is_target:
        extra = "<b>Vai trò:</b> Nút mục tiêu (Target)<br>"
        if pred is not None:
            lvl_vi = localize_alert_level(pred["alert_level"])
            extra += f"<b>Mức cảnh báo:</b> {lvl_vi}<br><b>Phân vị bất thường:</b> {float(pred['graphsage_percentile']):.2f}% (score: {float(pred['graphsage_score']):.4f})<br>"
        extra += f"<b>Trạng thái:</b> {completeness}<br>"
        return {
            "group": "Nút mục tiêu (Target)",
            "color": "#FACC15",
            "border": "#FFFFFF",
            "size": 16,
            "priority": (3, 999.0),
            "hover_extra": extra,
        }
    if pred is not None:
        raw_lvl = str(pred["alert_level"])
        lvl_vi = localize_alert_level(raw_lvl)
        pct = float(pred["graphsage_percentile"])
        sc = float(pred["graphsage_score"])
        if raw_lvl in ("High anomaly", "Very high anomaly"):
            col, sz, grp = "#EF4444", 13, "Bất thường cao (>=P99)"
        elif raw_lvl == "Elevated anomaly":
            col, sz, grp = "#F59E0B", 11, "Bất thường (>=P95)"
        else:
            col, sz, grp = "#22D3EE", 9, "Bình thường (<P95)"
        return {
            "group": grp,
            "color": col,
            "border": "#0B1220",
            "size": sz,
            "priority": (2 if raw_lvl != "Below threshold" else 1, sc),
            "hover_extra": f"<b>Mức cảnh báo:</b> {lvl_vi}<br><b>Phân vị bất thường:</b> {pct:.2f}% (score: {sc:.4f})<br><b>Trạng thái:</b> {completeness}<br>",
        }
    if completeness == "stub_reference":
        return {
            "group": "Stub (stub_reference)",
            "color": "#94A3B8",
            "border": "#0B1220",
            "size": 8,
            "priority": (0, 0.0),
            "hover_extra": "<b>Phân vị bất thường:</b> Chưa chấm điểm<br><b>Trạng thái:</b> stub_reference<br>",
        }
    return {
        "group": "Bình thường (Full)",
        "color": "#38BDF8",
        "border": "#0B1220",
        "size": 9,
        "priority": (0, 0.001),
        "hover_extra": f"<b>Phân vị bất thường:</b> Chưa chấm điểm<br><b>Trạng thái:</b> {completeness}<br>",
    }


def _render_btc_graph_from_edges(
    edge_rows: list,
    db: Any,
    max_nodes: int,
    title: str,
    *,
    use_3d: bool = False,
) -> None:
    import networkx as nx

    if not edge_rows:
        st.info("Chưa có cạnh liên kết UTXO nào trong phạm vi đã chọn.")
        return

    g_full = nx.DiGraph()
    for r in edge_rows:
        u, v = str(r["source_txid"]), str(r["target_txid"])
        if u and v and u != v:
            g_full.add_edge(u, v)

    if len(g_full) == 0 or g_full.number_of_edges() == 0:
        st.info("Không có thành phần liên thông nào có ít nhất 1 cạnh trong phạm vi đã chọn.")
        return

    all_txids = list(g_full.nodes())
    comp_map: Dict[str, str] = {}
    pred_map: Dict[str, Dict[str, Any]] = {}

    for i in range(0, len(all_txids), 500):
        chunk = all_txids[i : i + 500]
        ph = ",".join(["?"] * len(chunk))
        for tr in db.conn.execute(
            f"SELECT txid, record_completeness FROM transactions WHERE txid IN ({ph})", chunk
        ).fetchall():
            comp_map[str(tr["txid"])] = str(tr["record_completeness"] or "stub_reference")
        for pr in db.conn.execute(
            f"SELECT txid, graphsage_score, graphsage_percentile, alert_level FROM anomaly_predictions WHERE txid IN ({ph})",
            chunk,
        ).fetchall():
            pred_map[str(pr["txid"])] = dict(pr)

    meta_all = {
        n: _btc_node_visual_meta(n, comp_map.get(n, "stub_reference"), pred_map.get(n))
        for n in all_txids
    }

    if len(g_full) > max_nodes:
        ranked = sorted(
            all_txids,
            key=lambda n: (meta_all[n]["priority"][0], meta_all[n]["priority"][1], g_full.degree(n)),
            reverse=True,
        )
        g = g_full.subgraph(set(ranked[:max_nodes])).copy()
        g.remove_nodes_from([n for n in list(g.nodes()) if g.degree(n) == 0])
    else:
        g = g_full

    _render_network_kpis(g, max_nodes=max_nodes, edge_sub="Cạnh UTXO có hướng thực tế")
    if g.number_of_nodes() == 0:
        st.info("Không còn nút liên kết nào sau khi áp dụng giới hạn hiển thị. Hãy tăng giới hạn số nút.")
        return

    # Highlight edges directly connected to >=P99 high-anomaly nodes
    hl_edges = {
        (u, v)
        for u, v in g.edges()
        if (pred_map.get(u, {}).get("alert_level") in ("High anomaly", "Very high anomaly"))
        or (pred_map.get(v, {}).get("alert_level") in ("High anomaly", "Very high anomaly"))
    }
    _render_graph_2d_or_3d(g, meta_all, title=title, use_3d=use_3d, highlight_edges=hl_edges)


def render_network_page(
    data: Any = None,
    transactions: Optional[pd.DataFrame] = None,
    edges: Optional[pd.DataFrame] = None,
    tx_to_node: Optional[Dict[int, int]] = None,
) -> None:
    render_page_title(
        "Mạng lưới giao dịch",
        "Hỗ trợ xem cục bộ 2-hop (kèm XAI Edge IG), toàn cảnh Khối/Bước thời gian và bản đồ Cụm bất thường trên cả 2D & 3D.",
    )

    # Top unified control bar: Scope Mode + Space Mode (2D/3D) + Max Nodes Slider (50–400)
    view_mode = st.radio(
        "Chế độ phạm vi",
        _NET_VIEW_MODES,
        horizontal=True,
        key="bg_net_view_mode",
    )
    dim_col, lim_col = st.columns([0.56, 0.44], vertical_alignment="center")
    with dim_col:
        dim_mode = st.radio(
            "Chế độ không gian",
            _NET_DIM_MODES,
            horizontal=True,
            key="bg_net_dim_mode",
        )
    with lim_col:
        max_nodes = st.slider(
            "Giới hạn số nút tối đa",
            50,
            400,
            250,
            25,
            key="bg_net_global_max_nodes",
        )
    use_3d = dim_mode.startswith("3D")

    # =========================================================================
    # MODE 1: CỤC BỘ QUANH GIAO DỊCH (2-HOP) — BITCOIN & ELLIPTIC (2D & 3D)
    # =========================================================================
    if view_mode == _NET_VIEW_MODES[0]:
        net_mode = st.radio(
            "Nguồn đồ thị",
            ["Bitcoin Mainnet (UTXO 2-hop)", "Elliptic Research"],
            horizontal=True,
            key="bg_net_mode",
        )

        if net_mode.startswith("Bitcoin"):
            with st.container(key="bg_net_btc_container"):
                from web.bitcoin_phase6_pages import (
                    BTC_INFERENCE_LOCK,
                    _load_smoke_sample_txids,
                    get_cached_btc_online_explainer,
                )

                samples = _load_smoke_sample_txids()
                if "bg_net_btc_tx" not in st.session_state:
                    st.session_state["bg_net_btc_tx"] = st.session_state.get("selected_btc_xai_txid") or (samples[0] if samples else "")

                with st.form("bg_net_btc_form", clear_on_submit=False):
                    c1, c2 = st.columns([0.78, 0.22], vertical_alignment="bottom")
                    with c1:
                        tx_in = st.text_input("Bitcoin TXID trung tâm (64-hex)", key="bg_net_btc_tx")
                    with c2:
                        go_btn = st.form_submit_button("Hiển thị mạng lưới", type="primary", width="stretch")

                if go_btn and tx_in.strip():
                    try:
                        exp = get_cached_btc_online_explainer()
                        with st.spinner("Đang dựng đồ thị UTXO 2-hop và tính Causal Edge IG..."):
                            with BTC_INFERENCE_LOCK:
                                res = exp.explain_live_confirmed_txid(
                                    tx_in.strip(), max_ancestor_fetches=8, include_gnn_attribution=True, use_cache=True
                                )
                        st.session_state["bg_net_btc_res"] = res
                    except Exception as exc:
                        st.error(f"Không thể dựng đồ thị Bitcoin: {exc}")
                        return

                res = st.session_state.get("bg_net_btc_res") or st.session_state.get("bg_btc_last_xai")
                if res:
                    import networkx as nx

                    gnn_x = res.get("graphsage_xai") or {}
                    target_txid = str(res["txid"])
                    e_list = gnn_x.get("edge_attributions", [])
                    g = nx.DiGraph()
                    g.add_node(target_txid)
                    node_kind: Dict[str, str] = {target_txid: "full"}
                    edge_ig: Dict[tuple, float] = {}
                    for e in e_list[:max_nodes]:
                        u, v = str(e["source_txid"]), str(e["spending_txid"])
                        g.add_edge(u, v)
                        if u not in node_kind:
                            node_kind[u] = str(e.get("source_record_completeness", "stub_reference"))
                        if v not in node_kind:
                            node_kind[v] = "full"
                        edge_ig[(u, v)] = float(e.get("edge_ig_score_attr", 0.0))

                    sage_s = (res.get("scores") or {}).get("graphsage_autoencoder")
                    target_pred = (
                        {
                            "graphsage_score": float(sage_s["raw_score"]),
                            "graphsage_percentile": float(sage_s["reference_percentile"]),
                            "alert_level": "Very high anomaly"
                            if float(sage_s["reference_percentile"]) >= 99.5
                            else ("High anomaly" if float(sage_s["reference_percentile"]) >= 99.0 else ("Elevated anomaly" if float(sage_s["reference_percentile"]) >= 95.0 else "Below threshold")),
                        }
                        if sage_s
                        else None
                    )
                    meta_map = {
                        n: _btc_node_visual_meta(
                            n,
                            node_kind.get(n, "stub_reference"),
                            target_pred if n == target_txid else None,
                            is_target=(n == target_txid),
                        )
                        for n in g.nodes()
                    }
                    max_ig = max([abs(v) for v in edge_ig.values()] + [1e-9])
                    hl_edges = {
                        pair
                        for pair, ig_v in edge_ig.items()
                        if (abs(ig_v) / max_ig >= 0.45) or (target_txid in pair)
                    }
                    _render_network_kpis(g, max_nodes=max_nodes, edge_sub="Cạnh UTXO nhân quả 2-hop (Causal Edge IG)")
                    _render_graph_2d_or_3d(
                        g,
                        meta_map,
                        title=f"Đồ thị UTXO nhân quả 2-hop — {_short_tx_net(target_txid)}",
                        use_3d=use_3d,
                        highlight_edges=hl_edges,
                    )
                else:
                    st.caption("Nhập TXID Bitcoin Mainnet và bấm **Hiển thị mạng lưới** để xem đồ thị UTXO có hướng (2D hoặc 3D).")
        else:
            with st.container(key="bg_net_ell_container"):
                with st.form("bg_net_ell_form", clear_on_submit=False):
                    c1, c2, c3 = st.columns([0.52, 0.24, 0.24], vertical_alignment="bottom")
                    with c1:
                        tx_str = st.text_input("Elliptic TXID trung tâm", value=st.session_state.get("bg_net_ell_tx_val", "355098236"), key="bg_net_ell_tx")
                    with c2:
                        hops = st.slider("Số hop", 1, 2, 2, key="bg_net_ell_hops")
                    with c3:
                        render_ell = st.form_submit_button("Hiển thị", type="primary", width="stretch")

                if render_ell:
                    st.session_state["bg_net_ell_params"] = {
                        "tx_str": tx_str.strip(),
                        "hops": int(hops),
                    }
                    st.session_state["bg_net_ell_tx_val"] = tx_str.strip()

                params = st.session_state.get("bg_net_ell_params")
                if not params:
                    st.caption("Nhập mã **Elliptic TXID** (ví dụ: `355098236`, `355163044`) và bấm **Hiển thị** để dựng đồ thị lân cận (2D hoặc 3D).")
                    return

                if data is None or transactions is None or edges is None or tx_to_node is None:
                    from web.data_service import get_cached_elliptic_dataset

                    with st.spinner("Đang tải đồ thị Elliptic (được lưu cache cho các lần sau)..."):
                        data, transactions, edges, tx_to_node = get_cached_elliptic_dataset(str(ROOT / "data"), feature_mode="AF")

                tx_q = params["tx_str"]
                if not tx_q.isdigit() or int(tx_q) not in tx_to_node:
                    st.warning("Vui lòng nhập mã giao dịch Elliptic hợp lệ (ví dụ: `355098236`, `355163044`).")
                    return

                import networkx as nx
                from web.graph_service import extract_subgraph_nodes

                tx_int = int(tx_q)
                cap_local = min(int(max_nodes), 300)
                nid, sub_nodes, _, deg1, total_disc, _ = extract_subgraph_nodes(
                    tx_int, edges, tx_to_node, max_hops=params["hops"], max_nodes=cap_local
                )
                sub_ed = edges[edges["txId1"].isin(sub_nodes) & edges["txId2"].isin(sub_nodes)]
                g = nx.DiGraph()
                for n in sub_nodes:
                    g.add_node(int(n))
                for u, v in zip(sub_ed["txId1"].astype(int), sub_ed["txId2"].astype(int)):
                    if u != v:
                        g.add_edge(int(u), int(v))

                lbl_arr = data.y.numpy()
                txid_arr = transactions["txId"].to_numpy()
                meta_map: Dict[int, Dict[str, Any]] = {}
                for n in g.nodes():
                    y = int(lbl_arr[n])
                    lbl_txt = "Illicit (Bất hợp pháp)" if y == 1 else ("Licit (Hợp lệ)" if y == 0 else "Unknown")
                    if n == nid:
                        grp, col, sz, border = "Nút mục tiêu (Target)", "#FACC15", 16, "#FFFFFF"
                    elif y == 1:
                        grp, col, sz, border = "Illicit (Bất hợp pháp)", "#EF4444", 12, "#0B1220"
                    elif y == 0:
                        grp, col, sz, border = "Licit (Hợp lệ)", "#22D3EE", 9, "#0B1220"
                    else:
                        grp, col, sz, border = "Unknown (Chưa gắn nhãn)", "#94A3B8", 8, "#0B1220"
                    meta_map[n] = {
                        "group": grp,
                        "color": col,
                        "border": border,
                        "size": sz,
                        "hover_extra": f"<b>Elliptic TXID:</b> {int(txid_arr[n])}<br><b>Nhãn:</b> {lbl_txt}<br>",
                    }

                hl_edges = {(u, v) for u, v in g.edges() if u == nid or v == nid}
                _render_network_kpis(g, max_nodes=cap_local, edge_sub=f"Bậc 1-hop mục tiêu: {deg1} · Tổng khám phá: {total_disc}")
                _render_graph_2d_or_3d(
                    g,
                    meta_map,
                    title=f"Mạng lưới lân cận Elliptic #{tx_int} ({params['hops']}-hop)",
                    use_3d=use_3d,
                    highlight_edges=hl_edges,
                )

    # =========================================================================
    # MODE 2: TOÀN CẢNH THEO KHỐI (BITCOIN) / BƯỚC THỜI GIAN (ELLIPTIC)
    # =========================================================================
    elif view_mode == _NET_VIEW_MODES[1]:
        ov_branch = st.radio(
            "Nguồn dữ liệu toàn cảnh",
            ["Bitcoin Mainnet (SQLite)", "Elliptic Research (Steps 1–49)"],
            horizontal=True,
            key="bg_net_ov_branch",
        )

        if ov_branch.startswith("Bitcoin"):
            from bitcoin_monitor.monitoring_database import MonitoringDatabase

            target_db = _monitor_cfg.get_active_monitor_db_path()
            if not target_db.is_file():
                st.info("Chưa có cơ sở dữ liệu giám sát Bitcoin Mainnet.")
                return

            with MonitoringDatabase(target_db, readonly=True) as db:
                blk_rows = db.conn.execute(
                    "SELECT DISTINCT block_height FROM blocks ORDER BY block_height DESC LIMIT 40"
                ).fetchall()
                blk_options = ["Tất cả giao dịch gần nhất"] + [f"Block #{int(r['block_height'])}" for r in blk_rows]

                with st.form("bg_net_ov_btc_form", clear_on_submit=False):
                    c1, c2 = st.columns([0.76, 0.24], vertical_alignment="bottom")
                    with c1:
                        sel_blk = st.selectbox("Chọn khối Bitcoin (block_height)", blk_options, key="bg_net_ov_blk_sel")
                    with c2:
                        st.form_submit_button("Cập nhật đồ thị", type="primary", width="stretch")

                if sel_blk == "Tất cả giao dịch gần nhất":
                    edge_rows = [
                        dict(r)
                        for r in db.conn.execute(
                            "SELECT source_txid, target_txid FROM utxo_edges ORDER BY rowid DESC LIMIT 2500"
                        ).fetchall()
                    ]
                    title = "Toàn cảnh mạng lưới UTXO Bitcoin Mainnet (giao dịch gần nhất)"
                else:
                    bh = int(sel_blk.replace("Block #", "").strip())
                    edge_rows = [
                        dict(r)
                        for r in db.conn.execute(
                            "SELECT source_txid, target_txid FROM utxo_edges WHERE target_block_height = ? LIMIT 3000",
                            (bh,),
                        ).fetchall()
                    ]
                    title = f"Toàn cảnh mạng lưới UTXO — Bitcoin Block #{bh:,}"

                _render_btc_graph_from_edges(edge_rows, db, max_nodes=int(max_nodes), title=title, use_3d=use_3d)
        else:
            with st.form("bg_net_ov_ell_form", clear_on_submit=False):
                c1, c2 = st.columns([0.76, 0.24], vertical_alignment="bottom")
                with c1:
                    sel_step = st.slider("Chọn bước thời gian Elliptic (time_step)", 1, 49, 32, 1, key="bg_net_ov_ell_step")
                with c2:
                    do_ell_ov = st.form_submit_button("Hiển thị toàn cảnh", type="primary", width="stretch")

            if do_ell_ov:
                st.session_state["bg_net_ov_ell_step_saved"] = int(sel_step)

            step_val = st.session_state.get("bg_net_ov_ell_step_saved")
            if step_val is None:
                st.caption("Chọn **time_step (1–49)** và bấm **Hiển thị toàn cảnh** để vẽ cấu trúc mạng lưới Elliptic (2D hoặc 3D).")
                return

            if data is None or transactions is None or edges is None:
                from web.data_service import get_cached_elliptic_dataset

                with st.spinner("Đang tải đồ thị Elliptic (cached)..."):
                    data, transactions, edges, tx_to_node = get_cached_elliptic_dataset(str(ROOT / "data"), feature_mode="AF")

            import networkx as nx

            cap_n = int(max_nodes)
            step_df = transactions[transactions["time_step"] == step_val]
            step_nids = set(step_df["node_index"].astype(int).tolist())
            step_edges = edges[edges["txId1"].isin(step_nids) & edges["txId2"].isin(step_nids)]

            g_full = nx.DiGraph()
            for u, v in zip(step_edges["txId1"].astype(int), step_edges["txId2"].astype(int)):
                if u != v:
                    g_full.add_edge(int(u), int(v))

            if len(g_full) == 0:
                st.info(f"Không có cạnh liên kết nào tại time_step = {step_val}.")
                return

            lbl_arr = data.y.numpy()
            txid_arr = transactions["txId"].to_numpy()
            meta_all: Dict[int, Dict[str, Any]] = {}
            for n in g_full.nodes():
                y = int(lbl_arr[n])
                if y == 1:
                    grp, col, sz, pri = "Illicit (Bất hợp pháp)", "#EF4444", 13, 2
                elif y == 0:
                    grp, col, sz, pri = "Licit (Hợp lệ)", "#22D3EE", 9, 1
                else:
                    grp, col, sz, pri = "Unknown (Chưa gắn nhãn)", "#94A3B8", 8, 0
                meta_all[n] = {
                    "group": grp,
                    "color": col,
                    "border": "#0B1220",
                    "size": sz,
                    "pri": pri,
                    "hover_extra": f"<b>Elliptic TXID:</b> {int(txid_arr[n])}<br><b>Nhãn gốc:</b> {grp}<br><b>Time step:</b> {step_val}<br>",
                }

            if len(g_full) > cap_n:
                ranked = sorted(g_full.nodes(), key=lambda n: (meta_all[n]["pri"], g_full.degree(n)), reverse=True)
                g = g_full.subgraph(set(ranked[:cap_n])).copy()
                g.remove_nodes_from([n for n in list(g.nodes()) if g.degree(n) == 0])
            else:
                g = g_full

            hl_edges = {(u, v) for u, v in g.edges() if int(lbl_arr[u]) == 1 or int(lbl_arr[v]) == 1}
            _render_network_kpis(g, max_nodes=cap_n, edge_sub=f"Elliptic Time Step #{step_val}")
            _render_graph_2d_or_3d(
                g,
                meta_all,
                title=f"Toàn cảnh mạng lưới Elliptic — Time Step #{step_val}",
                use_3d=use_3d,
                highlight_edges=hl_edges,
            )

    # =========================================================================
    # MODE 3: BẢN ĐỒ CỤM BẤT THƯỜNG (GLOBAL ANOMALY MAP >= P95 + 1-HOP)
    # =========================================================================
    else:
        from bitcoin_monitor.monitoring_database import MonitoringDatabase

        target_db = _monitor_cfg.get_active_monitor_db_path()
        if not target_db.is_file():
            st.info("Chưa có cơ sở dữ liệu giám sát Bitcoin Mainnet.")
            return

        with MonitoringDatabase(target_db, readonly=True) as db:
            if not db.has_monitoring_tables():
                st.info("Chưa có dữ liệu cảnh báo bất thường trong Monitoring DB.")
                return
            al_rows = db.conn.execute(
                "SELECT DISTINCT txid FROM anomaly_predictions WHERE alert_level != 'Below threshold'"
            ).fetchall()
            al_txids = [str(r["txid"]) for r in al_rows]
            if not al_txids:
                st.info("Chưa ghi nhận giao dịch nào đạt mức cảnh báo >= P95 trong Monitoring DB.")
                return

            edge_rows = []
            seen_edges = set()
            for i in range(0, len(al_txids), 400):
                chunk = al_txids[i : i + 400]
                ph = ",".join(["?"] * len(chunk))
                for er in db.conn.execute(
                    f"SELECT source_txid, target_txid FROM utxo_edges WHERE source_txid IN ({ph}) OR target_txid IN ({ph})",
                    chunk + chunk,
                ).fetchall():
                    pair = (str(er["source_txid"]), str(er["target_txid"]))
                    if pair not in seen_edges:
                        seen_edges.add(pair)
                        edge_rows.append({"source_txid": pair[0], "target_txid": pair[1]})

            st.caption(
                f"Đã truy vấn **{len(al_txids):,}** giao dịch cảnh báo (`>= P95`) và **{len(edge_rows):,}** cạnh UTXO 1-hop liên kết trực tiếp."
            )
            _render_btc_graph_from_edges(
                edge_rows,
                db,
                max_nodes=int(max_nodes),
                title="Bản đồ Cụm bất thường toàn hệ thống (Giao dịch >= P95 + Lân cận UTXO 1-hop)",
                use_3d=use_3d,
            )


# =============================================================================
# PAGE 6 — NGHIÊN CỨU MÔ HÌNH (LAZY SECTION EXECUTION — ZERO LEGACY MIXING!)
# =============================================================================
def render_model_research_page() -> None:
    from web.elliptic_phase6_service import (
        load_elliptic_analytics_tables,
        load_phase5_elliptic_fidelity_csvs,
    )

    render_page_title(
        "Nghiên cứu mô hình",
        "Tổng hợp kết quả thực nghiệm đã kiểm toán (5 seeds · NoTS 165 features) và đánh giá XAI.",
    )

    active_sec = st.radio(
        "Mục nghiên cứu",
        ["Kết quả chính", "So sánh bài báo", "Ablation Study", "XAI Evaluation", "Thí nghiệm cũ"],
        horizontal=True,
        label_visibility="collapsed",
        key="bg_research_section_radio",
    )

    if active_sec == "Kết quả chính":
        tables = load_elliptic_analytics_tables()
        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi_card("Official Tri-Fusion (Test F1)", "81.49%", "± 0.92% · Val F1 #1/16: 98.48%", COLORS["accent"])
        with k2:
            render_kpi_card("RF + BiDir-GraphSAGE (Đối sánh)", "82.35%", "± 0.38% · Highest observed Test F1", COLORS["success"])
        with k3:
            render_kpi_card("Weber et al. (2019) RF AF", "78.80%", "Train 1–34 (khác split protocol)", COLORS["muted"])

        abl_df = tables["ablation_summary"]
        if not abl_df.empty and {"Config_ID", "Model_Name", "Test_F1_Mean", "Test_Precision_Mean", "Test_Recall_Mean", "Test_PR_AUC_Mean"}.issubset(abl_df.columns):
            key_ids = ["A1", "A2", "A5", "A7", "A9"]
            sub_m = abl_df[abl_df["Config_ID"].isin(key_ids)].copy() if abl_df["Config_ID"].isin(key_ids).any() else abl_df.head(6).copy()
            sub_m["Label"] = sub_m["Config_ID"].astype(str) + " · " + sub_m["Model_Name"].astype(str)
            melt_m = sub_m.melt(
                id_vars=["Label"],
                value_vars=["Test_F1_Mean", "Test_Precision_Mean", "Test_Recall_Mean", "Test_PR_AUC_Mean"],
                var_name="Metric",
                value_name="Score",
            )
            fig_m = px.bar(
                melt_m, x="Label", y="Score", color="Metric", barmode="group",
                color_discrete_sequence=["#38BDF8", "#22C55E", "#F59E0B", "#94A3B8"],
            )
            style_minimal_plotly(fig_m, title="Hiệu năng Historical Test (5 seeds · Mean)", height=360, y_title="Điểm số")
            render_plotly(fig_m)

        drift_df = tables["regime_drift"]
        if not drift_df.empty:
            with st.expander("Bảng số liệu chi tiết & Concept Drift (Steps 43–49)", expanded=False):
                st.dataframe(drift_df, width="stretch", hide_index=True)
                st.dataframe(abl_df, width="stretch", hide_index=True)

    elif active_sec == "So sánh bài báo":
        tables = load_elliptic_analytics_tables()
        w_df = tables["weber_comparison"]
        fig_w = px.bar(
            w_df, x="Model", y="Reported_Test_F1", color="Source",
            color_discrete_sequence=["#64748B", "#38BDF8", "#22C55E"],
        )
        style_minimal_plotly(fig_w, title="So sánh Historical Test Illicit F1 với Weber et al. (2019)", height=340, y_title="Illicit F1")
        render_plotly(fig_w)
        st.caption(
            "Lưu ý giao thức: Weber et al. (2019) huấn luyện trực tiếp trên steps 1–34 (không tách Validation); "
            "nghiên cứu này huấn luyện trên steps 1–30 và khóa trọng số/ngưỡng hoàn toàn trên Validation 31–34."
        )
        with st.expander("Bảng đối chiếu chi tiết", expanded=False):
            st.dataframe(w_df, width="stretch", hide_index=True)

    elif active_sec == "Ablation Study":
        tables = load_elliptic_analytics_tables()
        g_abl = tables["graph_ablation"]
        err_c = tables["error_correction"]
        if not g_abl.empty:
            col_x = g_abl.columns[0]
            col_y = "Test_F1_Mean" if "Test_F1_Mean" in g_abl.columns else g_abl.select_dtypes(include=[np.number]).columns[0]
            fig_a = px.bar(g_abl, x=col_x, y=col_y, color_discrete_sequence=["#38BDF8"])
            style_minimal_plotly(fig_a, title="Graph Ablation: Ego-only vs Forward-only vs BiDir vs No-Edge", height=320)
            render_plotly(fig_a)
        with st.expander("Bảng chi tiết Ablation & GNN Error Correction", expanded=False):
            if not g_abl.empty:
                st.dataframe(g_abl, width="stretch", hide_index=True)
            if not err_c.empty:
                st.dataframe(err_c, width="stretch", hide_index=True)

    elif active_sec == "XAI Evaluation":
        p5_csv = load_phase5_elliptic_fidelity_csvs()
        ff = p5_csv["feature_fidelity"]
        ef = p5_csv["edge_fidelity"]
        c1, c2 = st.columns(2)
        with c1:
            ff20 = ff[ff["budget_pct"] == 20]
            fig_ff = px.bar(
                ff20, x="explanation_method", y="top_vs_random_ratio", color="branch",
                color_discrete_sequence=["#38BDF8", "#22C55E"],
            )
            fig_ff.add_hline(y=1.0, line_dash="dash", line_color="#EF4444")
            style_minimal_plotly(fig_ff, title="Feature Fidelity vs Random (Tỷ số Top/Random · 20%)", height=320, y_title="Top / Random")
            render_plotly(fig_ff)
        with c2:
            ef20 = ef[ef["budget_pct"] == 20]
            fig_ef = px.bar(
                ef20, x="explanation_method", y="top_vs_random_ratio", color="branch",
                color_discrete_sequence=["#38BDF8", "#22C55E"],
            )
            fig_ef.add_hline(y=1.0, line_dash="dash", line_color="#EF4444")
            style_minimal_plotly(fig_ef, title="Edge Fidelity vs Random (Directional IG 2.58x vs GNNExplainer 0.43x)", height=320, y_title="Top / Random")
            render_plotly(fig_ef)
        with st.expander("Bảng chi tiết Feature/Edge Fidelity, Stability & Runtime", expanded=False):
            st.dataframe(ff, width="stretch", hide_index=True)
            st.dataframe(ef, width="stretch", hide_index=True)

    else:
        st.caption(
            "Khu vực lưu trữ riêng các thí nghiệm cũ (Week 3–6: RF 70% + GAT 30%, AF 166 features). "
            "Không trộn với mô hình chính thức Tri-Fusion (NoTS 165 features)."
        )
        with st.form("bg_leg_lookup_form", clear_on_submit=False):
            leg_tx = st.number_input("Tra cứu nhanh artifact Legacy Week 6 (RF 70% + GAT 30%)", min_value=0, value=17387772, step=1, key="bg_leg_tx")
            do_lookup = st.form_submit_button("Tra cứu Legacy Artifact", type="primary")
        if do_lookup:
            try:
                from streamlit_xai_backend import get_full_dataset_transaction_record

                with st.spinner("Đang tải chỉ mục artifact Legacy Week 6 (cached)..."):
                    full_bundle = _get_cached_legacy_xai_index(str(ROOT))
                rec = get_full_dataset_transaction_record(full_bundle, int(leg_tx))
                if rec:
                    st.json({
                        "transaction_id": rec["transaction_id"],
                        "ground_truth_status": rec["ground_truth_status"],
                        "p_rf_legacy": rec["prediction"]["p_rf"],
                        "p_gat_legacy": rec["prediction"]["p_gat"],
                        "p_fusion_70_30": rec["prediction"]["p_fusion"],
                        "shap_status": rec["shap_status"],
                        "gnn_status": rec["gnn_status"],
                    })
                else:
                    st.warning("Không tìm thấy TXID trong tập artifact legacy.")
            except Exception as exc:
                st.warning(f"Không thể đọc artifact legacy: {exc}")


# =============================================================================
# PAGE 7 — CÀI ĐẶT (LIGHTWEIGHT INTEGRITY CHECK — ZERO EAGER MODEL LOADING)
# =============================================================================
def render_settings_page(db_path: Optional[Path] = None) -> None:
    from web.bitcoin_phase6_pages import get_btc_frozen_integrity_summary
    from web.elliptic_phase6_service import get_elliptic_frozen_integrity_summary

    target_db = Path(db_path) if db_path is not None else _monitor_cfg.get_active_monitor_db_path()
    render_page_title(
        "Cài đặt & Sức khỏe hệ thống",
        "Kiểm tra tính toàn vẹn mô hình đóng băng, trạng thái tiến trình và cấu hình giới hạn vận hành an toàn.",
    )

    ell_info = get_elliptic_frozen_integrity_summary()
    btc_info = get_btc_frozen_integrity_summary()
    svc = get_service_status(target_db)
    rss = get_current_process_rss_mb()

    # Check GPU VRAM only if torch is already imported (avoid triggering cold torch import on Settings)
    vram = 0.0
    device_lbl = "Lazy (CPU/CUDA)"
    if "torch" in sys.modules:
        torch_mod = sys.modules["torch"]
        if torch_mod.cuda.is_available():
            vram = float(torch_mod.cuda.memory_allocated()) / (1024 ** 2)
            device_lbl = "CUDA"
        else:
            device_lbl = "CPU"

    db_sz = target_db.stat().st_size if target_db.is_file() else 0
    cache_root = FINAL_XAI_ROOT / "cache"
    cache_sz = sum(f.stat().st_size for f in cache_root.rglob("*") if f.is_file()) if cache_root.exists() else 0
    counters = get_runtime_load_counters()

    r1 = st.columns(3)
    with r1[0]:
        ok_h = bool(ell_info["all_verified"] and btc_info["all_verified"])
        render_kpi_card("Toàn vẹn mô hình", "Đã xác minh" if ok_h else "Lỗi", "55/55 Elliptic + 6/6 Bitcoin SHA256", COLORS["success"] if ok_h else COLORS["critical"])
    with r1[1]:
        render_kpi_card("Trạng thái dịch vụ", localize_service_state(svc["state"]), f"PID: {svc['pid'] or '—'} · Nhịp tim: {svc['heartbeat_age_seconds'] or '—'}s", COLORS["accent"])
    with r1[2]:
        render_kpi_card("GPU / RAM", f"{rss:.0f} MiB", f"VRAM: {vram:.0f} MiB ({device_lbl})")

    r2 = st.columns(3)
    with r2[0]:
        render_kpi_card("Dung lượng cơ sở dữ liệu", _format_bytes(db_sz), f"XAI Cache: {_format_bytes(cache_sz)}")
    with r2[1]:
        render_kpi_card("Kết nối API", "HTTPS giới hạn tốc độ", "mempool.space → blockstream.info")
    with r2[2]:
        render_kpi_card("Mô hình đang dùng", "Seed 42 đóng băng", "Tri-Fusion (165) · Causal SAGE (26)")

    with st.expander("Cài đặt nâng cao (Advanced Settings)", expanded=False):
        st.session_state["sys_poll_interval"] = st.slider("Poll interval (giây)", 5.0, 60.0, float(st.session_state.get("sys_poll_interval", 12.0)), 1.0)
        st.session_state["sys_conf_depth"] = st.slider("Confirmation depth (blocks)", 1, 6, int(st.session_state.get("sys_conf_depth", 1)), 1)
        st.session_state["sys_max_queue"] = st.number_input("Max inference queue", 100, 50000, int(st.session_state.get("sys_max_queue", 5000)), 100)
        st.session_state["sys_xai_timeout"] = st.slider("XAI timeout (giây)", 5.0, 60.0, float(st.session_state.get("sys_xai_timeout", 30.0)), 5.0)
        st.caption(
            f"Elliptic: `{ell_info['bundle_id']}` · "
            f"Bitcoin: `{btc_info['bundle_id']}` · "
            f"Python {platform.python_version()} · "
            f"Cache loads (Dataset={counters['elliptic_dataset']}, EllipticRT={counters['elliptic_runtime']}, "
            f"BtcScorer={counters['btc_scorer']}, BtcXAI={counters['btc_online_explainer']})"
        )
