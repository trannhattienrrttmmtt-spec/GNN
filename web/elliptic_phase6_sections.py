# -*- coding: utf-8 -*-
"""Phase 6 — Modular Elliptic Research UI Sections (`elliptic_phase6_sections.py`).

Provides:
- `render_elliptic_phase6_overview_banner`: Official Tri-Fusion (81.49%) vs Comparison RF+BiDir-GraphSAGE (82.35%)
  KPIs, 55/55 SHA256 verification status, and XAI readiness.
- `render_elliptic_phase6_inference_panel`: Live frozen-model 5-model selector & Elliptic txId inference.
- `render_elliptic_blockchain_network_page`: Dedicated Page 3 — Interactive Elliptic Blockchain Network.
- `render_elliptic_phase6_analytics_section`: Real CSV Ablation, Error Correction, Steps 43-49 Drift, & Weber (2019).
- `render_elliptic_phase5_xai_section`: Phase 5 Tri-Fusion + RF/XGB TreeSHAP + BiDir-GraphSAGE Feature IG +
  Official Directional Edge IG (with on-demand generation & cache, zero unit conflation).
"""
from __future__ import annotations

import json
from typing import Any, Dict

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from web.elliptic_phase6_service import (
    ELLIPTIC_MODEL_CHOICES,
    generate_on_demand_elliptic_xai,
    load_elliptic_analytics_tables,
    load_elliptic_phase6_runtime,
    load_phase5_elliptic_xai_tables,
    run_elliptic_live_inference,
)
from web.graph_service import build_transaction_graph, extract_subgraph_nodes


def render_elliptic_phase6_overview_banner(kpi_card_fn: Any) -> None:
    """Display verified Phase 4/5/6 Elliptic frozen model & XAI readiness summary."""
    with st.container(border=True):
        st.markdown("#### 🏆 Mô Hình Chính Thức Đã Đóng Băng (Elliptic Research · 5 Seeds)")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card_fn(
                "Official Tri-Fusion (Test F1)",
                "81.49% ± 0.92%",
                "Val F1 #1/16: 98.48% ± 0.06% · final-tri_fusion-5seeds",
                accent="#38BDF8",
            )
        with c2:
            kpi_card_fn(
                "RF + BiDir-GraphSAGE (Đối sánh)",
                "82.35% ± 0.38%",
                "Highest observed Hist. Test F1 (Val #6/16: 98.07%)",
                accent="#F59E0B",
            )
        with c3:
            kpi_card_fn(
                "Model & Artifact Integrity",
                "55 / 55 SHA256",
                "165 NoTS features · 0 temporal leakage · Seed 42 active",
                accent="#22C55E",
            )
        with c4:
            kpi_card_fn(
                "Phase 5 XAI Readiness",
                "VERIFIED",
                "RF/XGB TreeSHAP (<1e-6) + Directional Edge IG (2.58x)",
                accent="#38BDF8",
            )
        st.caption(
            "Ghi chú minh bạch: **Tri-Fusion (81.49%)** là mô hình chính thức được chọn theo Validation F1 (`#1/16`); "
            "**RF + BiDir-GraphSAGE (82.35%)** là mô hình đối sánh có Historical Test F1 quan sát cao nhất — không gộp nhầm hai kết quả."
        )


def render_elliptic_phase6_inference_panel(panel_heading_fn: Any, kpi_card_fn: Any) -> None:
    """Live frozen-model inference across all 5 Elliptic models (Seed 42) inside Transaction Detection."""
    with st.container(border=True):
        panel_heading_fn(
            "⚡ Suy Luận Trực Tiếp Mô Hình Đóng Băng Chính Thức (Phase 6 · Seed 42)",
            "Chạy inference trực tiếp từ StandardScaler_NoTS + RF_Tuned + XGB_Tuned + BiDir-GraphSAGE theo đúng giao thức temporal prefix <= t.",
            "⚡",
        )
        c_m, c_tx, c_btn = st.columns([0.44, 0.32, 0.24], vertical_alignment="bottom")
        with c_m:
            model_sel = st.selectbox("Chọn mô hình Elliptic đóng băng", ELLIPTIC_MODEL_CHOICES, key="p6_ell_model_sel")
        with c_tx:
            tx_in = st.text_input(
                "Nhập Elliptic Transaction ID (số nguyên)",
                value=str(st.session_state.get("p6_ell_txid", "355163044")),
                key="p6_ell_tx_in",
            )
        with c_btn:
            do_infer = st.button("⚡ Chạy Inference Thật", type="primary", use_container_width=True, key="p6_ell_infer_btn")

        if do_infer:
            try:
                tx_int = int(tx_in.strip())
                rt = load_elliptic_phase6_runtime()
                with st.spinner("Đang thực thi inference từ frozen checkpoints (temporal prefix <= t)..."):
                    res = run_elliptic_live_inference(rt, tx_int, model_choice=model_sel)
                st.session_state["p6_ell_last_res"] = res
                st.session_state["p6_ell_txid"] = str(tx_int)
            except ValueError:
                st.error("Elliptic Transaction ID phải là số nguyên dương (ví dụ: `355163044`, `355213280`, `232431890`).")
            except KeyError as exc:
                st.warning(str(exc))
            except Exception as exc:
                st.error(f"Lỗi inference Elliptic: {exc}")

        res = st.session_state.get("p6_ell_last_res")
        if res:
            comp = res["components"]
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                kpi_card_fn(
                    f"Dự đoán ({res['predicted_class']})",
                    f"{res['active_probability']:.4f}",
                    f"Ngưỡng Val: {res['active_threshold']:.2f} · {res['inference_latency_ms']:.1f} ms",
                    accent="#EF4444" if res["predicted_class"] == "Illicit" else "#22C55E",
                )
            with m2:
                kpi_card_fn("RF / XGB / BiDir-SAGE", f"{comp['p_rf']:.3f} / {comp['p_xgb']:.3f} / {comp['p_sage']:.3f}", f"Tri-Fusion: {comp['p_tri_fusion']:.4f}", accent="#38BDF8")
            with m3:
                gt_txt = res["ground_truth_status"]
                if res["split"] == "Historical Test (35–49)":
                    gt_disp = "Ẩn nhãn Test (Đánh giá khách quan)"
                elif res["is_unknown_ground_truth"]:
                    gt_disp = "Unknown (KHÔNG phải Licit)"
                else:
                    gt_disp = gt_txt
                kpi_card_fn("Split & Ground Truth", res["split"], gt_disp, accent="#94A3B8")
            with m4:
                diff_txt = f"Chênh saved npz: {res['live_vs_saved_abs_diff']:.2e}" if res["saved_artifact_available"] else "Live inference (ngoài Val/Test npz)"
                kpi_card_fn("Ngữ cảnh 2-hop", f"{res['subgraph_nodes_2hop']} nút · {res['subgraph_active_edges']} cạnh", diff_txt, accent="#F59E0B")


def render_elliptic_blockchain_network_page(
    data: Any,
    transactions: pd.DataFrame,
    edges: pd.DataFrame,
    tx_to_node: Dict[int, int],
    page_header_fn: Any,
    panel_heading_fn: Any,
    kpi_card_fn: Any,
) -> None:
    """Dedicated Page 3 — Interactive Elliptic Blockchain Network Explorer."""
    page_header_fn(
        "Mạng Lưới Đồ Thị Giao Dịch Elliptic (Blockchain Network)",
        "Khám phá cấu trúc dòng tiền UTXO 1–2 bước lân cận trên tập dữ liệu Elliptic (203.769 nút, 234.355 cạnh có hướng) kết hợp điểm Tri-Fusion.",
        "ELLIPTIC RESEARCH · BLOCKCHAIN NETWORK",
        show_loaded_status=False,
    )
    c1, c2, c3, c4 = st.columns([0.36, 0.20, 0.22, 0.22], vertical_alignment="bottom")
    with c1:
        tx_str = st.text_input("Elliptic Transaction ID trung tâm", value=str(st.session_state.get("p6_net_txid", "355098236")), key="p6_net_tx_in")
    with c2:
        hops = st.slider("Số bước lân cận (hops)", 1, 2, 2, key="p6_net_hops")
    with c3:
        max_n = st.slider("Giới hạn số nút hiển thị", 10, 120, 45, 5, key="p6_net_max_n")
    with c4:
        go_net = st.button("🕸️ Vẽ đồ thị mạng lưới", type="primary", use_container_width=True, key="p6_net_btn")

    try:
        tx_int = int(tx_str.strip())
    except ValueError:
        st.error("Vui lòng nhập mã giao dịch Elliptic dạng số nguyên.")
        return
    if tx_int not in tx_to_node:
        st.warning(f"Không tìm thấy Elliptic TXID `{tx_int}`.")
        return

    nid, sub_nodes, hop_map, deg_1hop, total_disc, truncated = extract_subgraph_nodes(
        tx_int, edges, tx_to_node, max_hops=hops, max_nodes=max_n
    )
    row_tx = transactions.iloc[nid]
    sub_edges = edges[edges["txId1"].isin(sub_nodes) & edges["txId2"].isin(sub_nodes)]

    g = nx.DiGraph()
    for n in sub_nodes:
        g.add_node(int(n))
    for _, er in sub_edges.iterrows():
        g.add_edge(int(er["txId1"]), int(er["txId2"]))
    pos = nx.spring_layout(g, seed=42)

    edge_x, edge_y = [], []
    for u, v in g.edges():
        edge_x.extend([pos[u][0], pos[v][0], None])
        edge_y.extend([pos[u][1], pos[v][1], None])

    node_x, node_y, node_cols, node_txt = [], [], [], []
    for n in g.nodes():
        node_x.append(pos[n][0])
        node_y.append(pos[n][1])
        yv = int(data.y[n].item())
        node_cols.append("#38BDF8" if n == nid else ("#EF4444" if yv == 1 else ("#22C55E" if yv == 0 else "#94A3B8")))
        node_txt.append(f"TX #{int(transactions.iloc[n]['txId'])} · Node #{n} · Step {int(transactions.iloc[n]['time_step'])}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(color="rgba(148,163,184,0.45)", width=1.2), hoverinfo="none"))
    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers",
            marker=dict(size=[18 if n == nid else 10 for n in g.nodes()], color=node_cols, line=dict(color="#0B1220", width=1)),
            text=node_txt,
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title=f"Đồ Thị Lân Cận {hops}-Hop Quanh Elliptic TX #{tx_int} ({len(sub_nodes)} nút · {len(sub_edges)} cạnh)",
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(16,28,48,0.6)",
        font_color="#E2E8F0",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=460,
    )

    k1, k2, k3 = st.columns(3)
    with k1:
        kpi_card_fn("Giao dịch trung tâm", f"#{tx_int}", f"Node #{nid} · Step {int(row_tx['time_step'])}", accent="#38BDF8")
    with k2:
        kpi_card_fn("Số nút đồ thị con", f"{len(sub_nodes)} / {total_disc}", f"{hops}-hop · Bậc 1-hop: {deg_1hop} · Cạnh: {len(sub_edges)}", accent="#F59E0B")
    with k3:
        lbl = int(data.y[nid].item())
        lbl_str = "Illicit (1)" if lbl == 1 else ("Licit (0)" if lbl == 0 else "Unknown (-1 · Không phải Licit)")
        kpi_card_fn("Nhãn gốc Elliptic", lbl_str, "Snapshot-transductive (0 cạnh xuyên step)", accent="#EF4444" if lbl == 1 else "#94A3B8")

    st.plotly_chart(fig, config={"responsive": True, "displayModeBar": False})


def render_elliptic_phase6_analytics_section(panel_heading_fn: Any) -> None:
    """Real CSV Ablation Study, Error Correction, Regime Drift (steps 43-49), and Weber (2019) comparison."""
    tables = load_elliptic_analytics_tables()

    with st.container(border=True):
        panel_heading_fn(
            "📊 Nghiên Cứu Đối Chứng 5 Seeds (Final Ablation Study · Mean ± SD)",
            "Số liệu tải trực tiếp từ `results/final_ablation/ablation_summary.csv` (ddof=1, 5 seeds: 42, 100, 777, 999, 2024).",
            "📊",
        )
        if not tables["ablation_summary"].empty:
            st.dataframe(tables["ablation_summary"], use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            panel_heading_fn("🔧 Sửa Lỗi GNN (Error Correction Summary)", "Số lượng FP/FN được sửa và phát sinh khi kết hợp BiDir-GraphSAGE", "🔧")
            if not tables["error_correction"].empty:
                st.dataframe(tables["error_correction"], use_container_width=True, hide_index=True)
    with c2:
        with st.container(border=True):
            panel_heading_fn("📉 Concept Drift (Steps 43–49 Dark Market Shutdown)", "Không ẩn sự suy giảm hiệu năng ở giai đoạn hậu đóng cửa chợ đen (steps 43–49)", "📉")
            if not tables["regime_drift"].empty:
                st.dataframe(tables["regime_drift"], use_container_width=True, hide_index=True)

    with st.container(border=True):
        panel_heading_fn(
            "📖 Đối Chiếu Tham Khảo Với Weber et al. (2019)",
            "Số liệu đối chiếu kèm chú thích khác biệt về tập huấn luyện (1–34 vs 1–30/31–34) — không tuyên bố SOTA hay tương đương tuyệt đối.",
            "📖",
        )
        st.dataframe(tables["weber_comparison"], use_container_width=True, hide_index=True)


def render_elliptic_phase5_xai_section(panel_heading_fn: Any, kpi_card_fn: Any) -> None:
    """Phase 5 Elliptic XAI: Tri-Fusion + RF/XGB TreeSHAP + BiDir-GraphSAGE Feature IG & Official Directional Edge IG."""
    with st.container(border=True):
        panel_heading_fn(
            "🧬 Phase 5 XAI Chính Thức — Tri-Fusion, TreeSHAP & Directional Edge IG",
            "Tích hợp mô hình Tri-Fusion đóng băng (Seed 42: 0.30 RF + 0.50 XGB + 0.20 BiDir-GraphSAGE, ngưỡng 0.42). Sử dụng Directional Edge IG (2.58x random) làm phương pháp giải thích cạnh chính thức.",
            "🧬",
        )
        p5 = load_phase5_elliptic_xai_tables()
        local_txs = p5["fusion_local"]["tx_id"].astype(int).tolist()

        c_sel, c_cust, c_btn = st.columns([0.36, 0.36, 0.28], vertical_alignment="bottom")
        with c_sel:
            pick_tx = st.selectbox("Chọn mẫu Validation đã có sẵn Phase 5 XAI (32 mẫu)", local_txs, key="p5_ell_xai_sel")
        with c_cust:
            custom_tx = st.text_input("Hoặc nhập bất kỳ Elliptic TXID nào để tạo XAI theo yêu cầu", value="", key="p5_ell_xai_custom")
        with c_btn:
            run_p5 = st.button("🧬 Hiển thị / Tạo Phase 5 XAI", type="primary", use_container_width=True, key="p5_ell_xai_btn")

        if run_p5:
            target_tx = int(custom_tx.strip()) if custom_tx.strip().isdigit() else int(pick_tx)
            try:
                rt = load_elliptic_phase6_runtime()
                with st.spinner(f"Đang nạp / tạo Phase 5 XAI (RF/XGB TreeSHAP + BiDir-SAGE Feature & Directional Edge IG) cho #{target_tx}..."):
                    res = generate_on_demand_elliptic_xai(rt, target_tx, ig_steps=32)
                st.session_state["p5_ell_xai_active"] = res
            except Exception as exc:
                st.error(f"Không thể tạo Phase 5 XAI cho TXID #{target_tx}: {exc}")

        xres = st.session_state.get("p5_ell_xai_active")
        if not xres:
            st.caption("Bấm **Hiển thị / Tạo Phase 5 XAI** để xem phân rã Tri-Fusion, RF/XGB TreeSHAP, BiDir-GraphSAGE Feature IG và Directional Edge IG (không trộn đơn vị).")
            return

        # 1. Model-level Tri-Fusion arithmetic decomposition
        st.markdown(
            f"**Giao dịch #{xres['tx_id']} · Node #{xres['node_index']} · Step {xres['time_step']}** · "
            f"Cache Hit: `{xres['cache_hit']}` (`{xres['elapsed_ms']:.1f} ms`) · "
            f"RF additivity err: `{xres['rf_additivity_err']:.2e}` · XGB additivity err: `{xres['xgb_additivity_err']:.2e}`"
        )
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            kpi_card_fn("Tri-Fusion P(Illicit)", f"{xres['p_tri_fusion']:.4f}", f"Ngưỡng 0.42 -> {'Illicit' if xres['p_tri_fusion'] >= xres['threshold'] else 'Licit'}", accent="#EF4444" if xres["p_tri_fusion"] >= xres["threshold"] else "#22C55E")
        with m2:
            kpi_card_fn("0.30 × P_RF", f"{xres['w_rf'] * xres['p_rf']:.4f}", f"P_RF = {xres['p_rf']:.4f}", accent="#38BDF8")
        with m3:
            kpi_card_fn("0.50 × P_XGB", f"{xres['w_xgb'] * xres['p_xgb']:.4f}", f"P_XGB = {xres['p_xgb']:.4f}", accent="#22C55E")
        with m4:
            kpi_card_fn("0.20 × P_SAGE", f"{xres['w_sage'] * xres['p_sage']:.4f}", f"P_SAGE = {xres['p_sage']:.4f} (NoEdge: {xres['p_sage_no_edges']:.4f})", accent="#F59E0B")

        # 2. Feature-level: Strictly separated Tabular Weighted SHAP vs BiDir-GraphSAGE IG
        fnames = [f"f_{i}" for i in range(165)]
        tab_sv = np.asarray(xres["tab_weighted_shap"], dtype=np.float64)
        sage_ig = np.asarray(xres["ig_feat_sage"], dtype=np.float64)

        col_f1, col_f2 = st.columns(2)
        with col_f1:
            top_t = np.argsort(np.abs(tab_sv))[::-1][:12][::-1]
            df_t = pd.DataFrame({"Feature (Anonymous)": [fnames[i] for i in top_t], "Weighted Tabular SHAP (Prob)": tab_sv[top_t]})
            fig_t = px.bar(
                df_t,
                x="Weighted Tabular SHAP (Prob)",
                y="Feature (Anonymous)",
                orientation="h",
                title="0.30·RF + 0.50·XGB Probability SHAP (80% Fusion Weight)",
                color=df_t["Weighted Tabular SHAP (Prob)"] >= 0,
                color_discrete_map={True: "#EF4444", False: "#38BDF8"},
            )
            fig_t.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(16,28,48,0.6)", font_color="#E2E8F0", height=360)
            st.plotly_chart(fig_t, config={"responsive": True, "displayModeBar": False})

        with col_f2:
            top_g = np.argsort(np.abs(sage_ig))[::-1][:12][::-1]
            df_g = pd.DataFrame({"Feature (Anonymous)": [fnames[i] for i in top_g], "BiDir-SAGE Feature IG (Prob)": sage_ig[top_g]})
            fig_g = px.bar(
                df_g,
                x="BiDir-SAGE Feature IG (Prob)",
                y="Feature (Anonymous)",
                orientation="h",
                title="BiDir-GraphSAGE Integrated Gradients (Đơn vị riêng — không cộng vào SHAP)",
                color=df_g["BiDir-SAGE Feature IG (Prob)"] >= 0,
                color_discrete_map={True: "#F59E0B", False: "#38BDF8"},
            )
            fig_g.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(16,28,48,0.6)", font_color="#E2E8F0", height=360)
            st.plotly_chart(fig_g, config={"responsive": True, "displayModeBar": False})

        # 3. Structural explanation: Official Directional Edge IG (Forward vs Reverse)
        edges = xres.get("directional_edges", [])
        if edges:
            st.markdown("##### 🔀 Giải Thích Cấu Trúc Cạnh Chính Thức: Directional Edge IG (Forward vs Reverse)")
            st.caption(
                "Cạnh ngược (`Reverse message`) chỉ là hướng truyền thông tin trong lớp `conv_rev` của BiDir-GraphSAGE cùng time_step — **không phải giao dịch Bitcoin chuyển ngược chiều**. "
                "Lưu ý: `GNNExplainer EdgeMask` chỉ đạt `0.43x` so với random ở Phase 5G nên không được dùng làm giải thích cạnh chính thức."
            )
            df_e = pd.DataFrame(edges).sort_values("ig_agg_abs_prob_attr", ascending=False).head(15)
            st.dataframe(
                df_e[["original_utxo_source_txid", "original_utxo_target_txid", "ig_fwd_prob_attr", "ig_rev_prob_attr", "ig_net_signed_prob_attr", "ig_agg_abs_prob_attr"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Giao dịch này không có cạnh truyền tin 2-hop nào — hệ thống không tạo giải thích cạnh giả.")
