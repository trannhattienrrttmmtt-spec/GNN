"""Streamlit Monitoring Page: `Giám sát Bitcoin trực tiếp` (`web/bitcoin_monitor_page.py`).

Implements Section B14:
- Preserves existing Dark FinTech aesthetic.
- Reads strictly from SQLite (`data/bitcoin_live/bitcoin_transactions.sqlite3`) in read-only mode.
- NEVER executes collectors or HTTP requests inside the Streamlit render loop.
- NEVER spawns duplicate background collectors on Streamlit rerun.
- NEVER displays fake anomaly scores or Illicit/Licit predictions.
- Displays all 10 required telemetry views:
  1. Collector status
  2. Total observed transactions
  3. Latest observed TXIDs
  4. Confirmed / unconfirmed counts
  5. Recent blocks
  6. Database size
  7. Last collection timestamp
  8. Graph statistics
  9. Feature completeness
  10. Collection errors
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bitcoin_data.config import DEFAULT_DB_PATH
from bitcoin_data.database import BitcoinDatabase
from bitcoin_data.feature_pipeline import FEATURE_NAMES_ORDERED
from bitcoin_data.graph_dataset_builder import build_cutoff_utxo_graph

MONITOR_DISCLAIMER_MESSAGE = (
    "Chế độ Giám sát Bitcoin trực tiếp đọc dữ liệu thực tế từ SQLite (chỉ đọc) phục vụ nền tảng "
    "Unsupervised Graph Anomaly Detection. Hệ thống không gán nhãn Illicit/Licit giả, không chạy mô hình Elliptic "
    "và chưa hiển thị điểm bất thường (điểm bất thường cấu trúc không đồng nghĩa với hành vi rửa tiền)."
)


def _format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024.0 * 1024.0):.2f} MB ({num_bytes:,} B)"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024.0:.1f} KB ({num_bytes:,} B)"
    return f"{num_bytes:,} B"


def get_active_monitor_db_path() -> Path:
    return DEFAULT_DB_PATH


def load_monitor_telemetry(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Read-only snapshot of SQLite telemetry without mutating DB or running collectors."""
    target_path = Path(db_path) if db_path is not None else get_active_monitor_db_path()
    if not target_path.is_file():
        return {
            "exists": False,
            "db_path": str(target_path),
        }

    with BitcoinDatabase(target_path, readonly=True) as db:
        summary = db.get_database_summary()

        latest_txs = [
            dict(r)
            for r in db.conn.execute(
                """
                SELECT txid, cohort_role, confirmation_state, block_height,
                       first_observed_utc, input_count, output_count,
                       total_output_sats, fee_sats, is_coinbase,
                       has_missing_data, source_mode, updated_at_utc
                FROM transactions
                WHERE record_completeness = 'full'
                ORDER BY updated_at_utc DESC, COALESCE(block_height, 0) DESC, txid ASC
                LIMIT 25
                """
            ).fetchall()
        ]

        recent_blocks = [
            dict(r)
            for r in db.conn.execute(
                """
                SELECT block_height, block_hash, tx_count, timestamp_unix,
                       size_bytes, weight_wu, in_best_chain, reorg_detected,
                       provider_used, collected_at_utc
                FROM blocks
                ORDER BY block_height DESC
                LIMIT 15
                """
            ).fetchall()
        ]

        recent_errors = [
            dict(r)
            for r in db.conn.execute(
                """
                SELECT id, collector_name, endpoint_or_txid, error_type,
                       http_status, error_message, occurred_at_utc
                FROM collection_errors
                ORDER BY id DESC
                LIMIT 20
                """
            ).fetchall()
        ]

        # Compute per-feature completeness across non-coinbase snapshots (sampled up to 15,000 rows for instant UI speed)
        snap_rows = db.conn.execute(
            """
            SELECT observation_mode, is_coinbase, features_json
            FROM feature_snapshots
            ORDER BY prediction_cutoff_unix DESC
            LIMIT 15000
            """
        ).fetchall()

        non_cb_total = 0
        present_counts = {fname: 0 for fname in FEATURE_NAMES_ORDERED}
        for r in snap_rows:
            if int(r["is_coinbase"]) == 1:
                continue
            non_cb_total += 1
            fdict = json.loads(str(r["features_json"]))
            for fname in FEATURE_NAMES_ORDERED:
                if fdict.get(fname) is not None:
                    present_counts[fname] += 1

        feature_completeness_rows: List[Dict[str, Any]] = []
        for fname in FEATURE_NAMES_ORDERED:
            present = present_counts[fname]
            pct = round(100.0 * present / non_cb_total, 2) if non_cb_total > 0 else 100.0
            feature_completeness_rows.append(
                {
                    "feature_name": fname,
                    "non_coinbase_present": present,
                    "non_coinbase_missing": max(0, non_cb_total - present),
                    "completeness_pct": pct,
                }
            )

        # Graph statistics (fast cutoff build on SQLite)
        _, _, _, graph_stats = build_cutoff_utxo_graph(db, observation_mode="confirmed_block")

    return {
        "exists": True,
        "db_path": str(target_path),
        "summary": summary,
        "latest_txs": latest_txs,
        "recent_blocks": recent_blocks,
        "recent_errors": recent_errors,
        "feature_completeness": feature_completeness_rows,
        "non_coinbase_evaluated": non_cb_total,
        "graph_stats": graph_stats,
    }


def render_bitcoin_monitor_page(
    page_header_fn: Any,
    panel_heading_fn: Any,
    kpi_card_fn: Any,
    db_path: Optional[Path] = None,
) -> None:
    """Render the read-only `Giám sát Bitcoin trực tiếp` dashboard."""
    page_header_fn(
        "Giám Sát Thu Thập Dữ Liệu Bitcoin Trực Tiếp (Live Mainnet Telemetry)",
        "Bảng điều khiển chỉ đọc từ SQLite theo dõi tiến độ thu thập khối đã xác nhận, mempool mới, đồ thị UTXO và chất lượng 27 đặc trưng on-chain.",
        "GIÁM SÁT BITCOIN MAINNET · PHASE 2",
        show_loaded_status=False,
    )

    st.info(MONITOR_DISCLAIMER_MESSAGE)

    col_refresh, col_cmd = st.columns([0.28, 0.72], vertical_alignment="center")
    with col_refresh:
        if st.button("🔄 Làm mới dữ liệu từ SQLite", key="btc_monitor_refresh_btn", use_container_width=True):
            pass
    with col_cmd:
        st.caption(
            "💡 Collector chạy độc lập qua CLI (`python collect_bitcoin_data.py historical --target 10000 --resume` "
            "hoặc `python collect_bitcoin_data.py live --resume`) — không chạy ngầm trong vòng lặp giao diện."
        )

    telemetry = load_monitor_telemetry(db_path=db_path)
    if not telemetry["exists"]:
        st.warning(
            f"Chưa tìm thấy cơ sở dữ liệu SQLite tại `{telemetry['db_path']}`. "
            "Hãy chạy lệnh CLI: `python collect_bitcoin_data.py historical --target 100 --resume` để khởi tạo dữ liệu thật."
        )
        return

    summary = telemetry["summary"]
    tx_s = summary["transactions"]
    blk_s = summary["blocks"]
    g_stats = telemetry["graph_stats"]
    checkpoints = summary["checkpoints"]

    # Collector status banner
    if checkpoints:
        status_parts = [f"{ck['collector_name']}: {ck['status']} ({ck['target_collected']:,} thu thập)" for ck in checkpoints]
        collector_status_text = " · ".join(status_parts)
    else:
        collector_status_text = "Chưa có checkpoint"

    # Top KPI Row 1: Transactions, Confirmed/Unconfirmed, Blocks, DB Size
    k1, k2, k3, k4 = st.columns(4, gap="small")
    with k1:
        kpi_card_fn(
            "🪙",
            "Tổng giao dịch đã tải đầy đủ",
            f"{tx_s['full_transactions']:,}",
            "#22D3EE",
            f"Target: {tx_s['target_transactions']:,} · Context nút: {tx_s['context_nodes']:,}",
        )
    with k2:
        kpi_card_fn(
            "✅",
            "Confirmed / Unconfirmed",
            f"{tx_s['confirmed_count']:,} / {tx_s['unconfirmed_count']:,}",
            "#22C55E",
            f"Reorg orphaned: {tx_s['reorg_orphaned_count']:,} · Coinbase: {tx_s['coinbase_count']:,}",
        )
    with k3:
        blk_range = (
            f"#{blk_s['min_block_height']:,} → #{blk_s['max_block_height']:,}"
            if blk_s["min_block_height"] is not None
            else "Chưa có block"
        )
        kpi_card_fn(
            "🧱",
            "Số Block Best-Chain",
            f"{blk_s['best_chain_blocks']:,}",
            "#F59E0B",
            blk_range,
        )
    with k4:
        kpi_card_fn(
            "💾",
            "Dung lượng SQLite DB",
            _format_bytes(summary["db_size_bytes"]).split(" (")[0],
            "#A855F7",
            f"Cập nhật cuối: {(tx_s['last_collection_utc'] or 'Chưa có')[:19]}",
        )

    # Top KPI Row 2: Collector Status, Graph Edges, Feature Completeness, Collection Errors
    conf_snap = summary["feature_snapshots"].get("confirmed_block", {})
    comp_ratio = float(conf_snap.get("non_coinbase_completeness_ratio", 1.0)) * 100.0
    m1, m2, m3, m4 = st.columns(4, gap="small")
    with m1:
        primary_st = checkpoints[0]["status"] if checkpoints else "IDLE"
        kpi_card_fn(
            "📡",
            "Trạng thái Collector",
            str(primary_st),
            "#38BDF8",
            collector_status_text[:68],
        )
    with m2:
        kpi_card_fn(
            "🕸️",
            "Cạnh đồ thị UTXO có hướng",
            f"{summary['edges']['total_utxo_edges']:,}",
            "#22D3EE",
            f"Cạnh nội bộ: {summary['edges']['internal_edge_ratio']:.2%} · WCC: {g_stats['weakly_connected_components']:,}",
        )
    with m3:
        kpi_card_fn(
            "🧬",
            "Độ đầy đủ 27 Đặc trưng",
            f"{comp_ratio:.2f}%",
            "#22C55E",
            f"Trên giao dịch thường (Thiếu dữ liệu thô: {tx_s['full_tx_with_missing_data']:,})",
        )
    with m4:
        err_cnt = int(summary["collection_errors_count"])
        kpi_card_fn(
            "🛡️",
            "Lỗi / Cảnh báo thu thập",
            f"{err_cnt:,}",
            "#F59E0B" if err_cnt > 0 else "#22C55E",
            f"Cơ sở dữ liệu: {Path(telemetry['db_path']).name}",
        )

    # Section 1: Collector Checkpoints & Graph Topology Statistics
    c_left, c_right = st.columns([1.15, 0.85], gap="medium")
    with c_left, st.container(border=True):
        panel_heading_fn(
            "1. Trạng Thái Tiến Trình Thu Thập (Collector Checkpoints)",
            f"Lần thu thập gần nhất (UTC): {tx_s['last_collection_utc'] or 'Chưa ghi nhận'}",
            "⚙️",
        )
        if checkpoints:
            ck_df = pd.DataFrame(
                [
                    {
                        "Collector": r["collector_name"],
                        "Trạng thái": r["status"],
                        "Target thu thập": r["target_collected"],
                        "Mục tiêu": r["target_goal"],
                        "Context nodes": r["context_collected"],
                        "HTTP Requests": r["requests_made"],
                        "Số lỗi": r["errors_count"],
                        "Cập nhật (UTC)": str(r["updated_at_utc"])[:19],
                        "Lệnh Resume": r["resume_command"] or "",
                    }
                    for r in checkpoints
                ]
            )
            st.dataframe(ck_df, use_container_width=True, hide_index=True)
        else:
            st.caption("Chưa có bản ghi checkpoint nào trong SQLite.")

    with c_right, st.container(border=True):
        panel_heading_fn(
            "2. Thống Kê Cấu Trúc Đồ Thị UTXO (`previous_tx → spending_tx`)",
            "Chỉ tạo cạnh khi có bằng chứng tiêu thụ outpoint UTXO thật (0 cạnh trùng địa chỉ)",
            "🕸️",
        )
        g_df = pd.DataFrame(
            [
                {"Chỉ số đồ thị": "Target nodes (Confirmed)", "Giá trị": f"{g_stats['target_nodes']:,}"},
                {"Chỉ số đồ thị": "Context nodes (Full + Stub)", "Giá trị": f"{g_stats['context_nodes']:,}"},
                {"Chỉ số đồ thị": "Tổng số cạnh UTXO có hướng", "Giá trị": f"{g_stats['total_edges']:,}"},
                {"Chỉ số đồ thị": "Tỷ lệ cạnh nội bộ (Full ↔ Full)", "Giá trị": f"{g_stats['internal_edge_ratio']:.2%}"},
                {"Chỉ số đồ thị": "Thành phần liên thông yếu (WCC)", "Giá trị": f"{g_stats['weakly_connected_components']:,}"},
                {"Chỉ số đồ thị": "Nút target cô lập (Isolated)", "Giá trị": f"{g_stats['isolated_target_nodes']:,}"},
                {"Chỉ số đồ thị": "Độ phủ cạnh đầu vào UTXO", "Giá trị": f"{g_stats['graph_input_edge_coverage_ratio']:.2%}"},
            ]
        )
        st.dataframe(g_df, use_container_width=True, hide_index=True)

    # Section 2: Latest Observed TXIDs
    with st.container(border=True):
        panel_heading_fn(
            "3. Các Giao Dịch Bitcoin Quan Sát Gần Nhất (`Latest Observed TXIDs`)",
            "Hiển thị tối đa 25 giao dịch mới nhất trong SQLite (giá trị tính bằng integer satoshis)",
            "🔎",
        )
        if telemetry["latest_txs"]:
            tx_df = pd.DataFrame(
                [
                    {
                        "TXID": r["txid"],
                        "Vai trò": r["cohort_role"],
                        "Trạng thái": r["confirmation_state"],
                        "Block": r["block_height"] if r["block_height"] is not None else "Mempool",
                        "Nguồn": r["source_mode"],
                        "Inputs": r["input_count"],
                        "Outputs": r["output_count"],
                        "Tổng Output (sats)": r["total_output_sats"],
                        "Phí (sats)": r["fee_sats"],
                        "Coinbase": bool(r["is_coinbase"]),
                        "Quan sát Mempool (UTC)": (r["first_observed_utc"] or "—")[:19],
                    }
                    for r in telemetry["latest_txs"]
                ]
            )
            st.dataframe(tx_df, use_container_width=True, hide_index=True)
        else:
            st.caption("Chưa có giao dịch nào được lưu.")

    # Section 3: Recent Blocks & Feature Completeness Chart
    b_col, f_col = st.columns([1.05, 0.95], gap="medium")
    with b_col, st.container(border=True):
        panel_heading_fn(
            "4. Các Khối Bitcoin Đã Thu Thập Gần Nhất (`Recent Blocks`)",
            "Lưu trữ block_hash & prev_block_hash để kiểm chứng chain reorganization khi resume",
            "🧱",
        )
        if telemetry["recent_blocks"]:
            blk_df = pd.DataFrame(
                [
                    {
                        "Block Height": r["block_height"],
                        "Block Hash": f"{str(r['block_hash'])[:12]}…{str(r['block_hash'])[-8:]}",
                        "Số TX trong Block": r["tx_count"],
                        "Thời gian Khối (UTC)": datetime.fromtimestamp(
                            int(r["timestamp_unix"]), tz=timezone.utc
                        ).strftime("%Y-%m-%d %H:%M:%S"),
                        "Best Chain": bool(r["in_best_chain"]),
                        "Reorg": bool(r["reorg_detected"]),
                        "Provider": r["provider_used"] or "mempool.space",
                    }
                    for r in telemetry["recent_blocks"]
                ]
            )
            st.dataframe(blk_df, use_container_width=True, hide_index=True)
        else:
            st.caption("Chưa có dữ liệu block đã xác nhận.")

    with f_col, st.container(border=True):
        panel_heading_fn(
            "5. Độ Đầy Đủ 27 Đặc Trưng On-Chain (`Feature Completeness`)",
            f"Đánh giá trên {telemetry['non_coinbase_evaluated']:,} snapshot giao dịch thường (không ép NaN thành 0)",
            "📊",
        )
        fc_df = pd.DataFrame(telemetry["feature_completeness"])
        fig = go.Figure(
            go.Bar(
                x=fc_df["completeness_pct"],
                y=fc_df["feature_name"],
                orientation="h",
                marker={"color": "#22D3EE"},
                hovertemplate="%{y}: %{x:.2f}% đầy đủ<extra></extra>",
            )
        )
        fig.update_layout(
            template="plotly_dark",
            height=340,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(11, 14, 24, 0.72)",
            margin={"l": 10, "r": 14, "t": 10, "b": 24},
            xaxis={"title": "% Đầy đủ (Non-Coinbase)", "range": [0, 105]},
            yaxis={"autorange": "reversed", "tickfont": {"size": 10}},
        )
        st.plotly_chart(fig, config={"responsive": True, "displayModeBar": False})

    # Section 4: Collection Errors & Gaps Log
    with st.container(border=True):
        panel_heading_fn(
            "6. Nhật Ký Lỗi, Rate-Limit & Khoảng Trống Thu Thập (`Collection Errors`)",
            f"Tổng số bản ghi sự kiện trong collection_errors: {summary['collection_errors_count']:,}",
            "🛡️",
        )
        if telemetry["recent_errors"]:
            err_df = pd.DataFrame(
                [
                    {
                        "ID": r["id"],
                        "Collector": r["collector_name"],
                        "Loại sự kiện": r["error_type"],
                        "HTTP": r["http_status"] if r["http_status"] is not None else "—",
                        "Endpoint / TXID": r["endpoint_or_txid"] or "—",
                        "Chi tiết": r["error_message"],
                        "Thời gian (UTC)": str(r["occurred_at_utc"])[:19],
                    }
                    for r in telemetry["recent_errors"]
                ]
            )
            st.dataframe(err_df, use_container_width=True, hide_index=True)
        else:
            st.success("0 lỗi thu thập hoặc cảnh báo HTTP 429 / Reorg nào được ghi nhận.")
