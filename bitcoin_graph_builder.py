from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import plotly.graph_objects as go

from bitcoin_api_client import COINBASE_ZERO_TXID, MAX_ALLOWED_NODES, TXID_HEX_PATTERN, validate_txid
from bitcoin_transaction_parser import format_btc_display, parse_transaction


def _upsert_utxo_edge(
    graph: nx.MultiDiGraph,
    source_txid: str,
    target_txid: str,
    spent_vout_index: int,
    value_sats: Optional[int],
    evidence_source: str,
    spending_vin_index: Optional[int] = None,
) -> None:
    """Insert or merge a proven UTXO spend edge (source_txid -> target_txid) keyed by spent_vout_index.

    - Deduplicates identical outpoints (same source_txid, target_txid, spent_vout_index).
    - Preserves multiple distinct outputs spent between the same transaction pair as multi-edges.
    """
    edge_key = int(spent_vout_index)
    if graph.has_edge(source_txid, target_txid, key=edge_key):
        existing = graph.edges[source_txid, target_txid, edge_key]
        if existing.get("value_sats") is None and value_sats is not None:
            existing["value_sats"] = int(value_sats)
        if existing.get("spending_vin_index") is None and spending_vin_index is not None:
            existing["spending_vin_index"] = int(spending_vin_index)
        prev_ev = str(existing.get("evidence_type", ""))
        if evidence_source not in prev_ev.split("+"):
            parts = sorted(set(filter(None, prev_ev.split("+"))) | {evidence_source})
            existing["evidence_type"] = "+".join(parts)
    else:
        graph.add_edge(
            source_txid,
            target_txid,
            key=edge_key,
            source_txid=source_txid,
            target_txid=target_txid,
            spent_vout_index=edge_key,
            spending_vin_index=spending_vin_index,
            value_sats=int(value_sats) if value_sats is not None else None,
            evidence_type=evidence_source,
        )


def build_utxo_graph(
    center_txid: str,
    raw_transactions: Dict[str, Dict[str, Any]],
    outspends_by_txid: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    max_nodes: int = 25,
    upstream_incomplete: bool = False,
    upstream_reasons: Optional[List[str]] = None,
) -> nx.MultiDiGraph:
    """Build a directed NetworkX MultiDiGraph strictly from proven UTXO spend linkages.

    Rules enforced:
    - Nodes are real 64-hex Bitcoin TXIDs.
    - Directed edges (A -> B) exist ONLY when an output of A is spent as an input of B.
    - Shared addresses NEVER generate edges.
    - Enforces max_nodes <= 30 deterministically around center_txid.
    """
    clean_center = validate_txid(center_txid)
    bounded_max_nodes = max(1, min(int(max_nodes), MAX_ALLOWED_NODES))
    outspends_map = outspends_by_txid or {}

    parsed_map: Dict[str, Dict[str, Any]] = {}
    for txid_key, raw_tx in raw_transactions.items():
        norm_id = validate_txid(txid_key)
        tx_outspends = outspends_map.get(norm_id) or outspends_map.get(txid_key)
        parsed_map[norm_id] = parse_transaction(raw_tx, raw_outspends=tx_outspends)

    if clean_center not in parsed_map:
        raise ValueError("Dữ liệu giao dịch trung tâm ({}) chưa có trong raw_transactions.".format(clean_center))

    # Collect all evidenced candidate UTXO links first
    candidate_links: List[Tuple[str, str, int, Optional[int], str, Optional[int]]] = []
    evidenced_neighbors_1hop: List[str] = []
    evidenced_neighbors_other: List[str] = []

    for txid, p_tx in parsed_map.items():
        # Evidence Type 1: vin references (prev_txid:prev_vout_index -> txid)
        for inp in p_tx["input_references"]:
            if inp["is_coinbase"]:
                continue
            prev_id = inp.get("prev_txid")
            prev_vout = inp.get("prev_vout_index")
            if (
                isinstance(prev_id, str)
                and TXID_HEX_PATTERN.fullmatch(prev_id)
                and prev_id != COINBASE_ZERO_TXID
                and isinstance(prev_vout, int)
            ):
                val_sats = inp.get("value_sats")
                # Also check if prev_id is in parsed_map and has output value
                if val_sats is None and prev_id in parsed_map:
                    prev_outs = parsed_map[prev_id]["output_references"]
                    if 0 <= prev_vout < len(prev_outs):
                        val_sats = prev_outs[prev_vout].get("value_sats")
                candidate_links.append(
                    (prev_id, txid, prev_vout, val_sats, "vin_prevout", inp.get("input_index"))
                )
                if txid == clean_center:
                    evidenced_neighbors_1hop.append(prev_id)
                else:
                    evidenced_neighbors_other.append(prev_id)

        # Evidence Type 2: outspends (txid:output_index -> spending_txid)
        for out in p_tx["output_references"]:
            if out.get("is_spent") is True:
                spend_id = out.get("spending_txid")
                out_idx = out.get("output_index")
                if (
                    isinstance(spend_id, str)
                    and TXID_HEX_PATTERN.fullmatch(spend_id)
                    and isinstance(out_idx, int)
                ):
                    candidate_links.append(
                        (
                            txid,
                            spend_id,
                            out_idx,
                            out.get("value_sats"),
                            "outspend",
                            out.get("spending_vin_index"),
                        )
                    )
                    if txid == clean_center:
                        evidenced_neighbors_1hop.append(spend_id)
                    else:
                        evidenced_neighbors_other.append(spend_id)

    # Deterministically select up to bounded_max_nodes starting from center_txid
    selected_nodes: List[str] = [clean_center]
    selected_set: Set[str] = {clean_center}
    truncated_by_node_limit = False

    # Prioritize nodes whose full transaction JSON was fetched, then 1-hop references, then 2-hop references
    ordered_candidates: List[str] = []
    for cand in evidenced_neighbors_1hop + sorted(parsed_map.keys()) + evidenced_neighbors_other:
        if cand not in selected_set and cand not in ordered_candidates:
            ordered_candidates.append(cand)

    for cand in ordered_candidates:
        if len(selected_nodes) < bounded_max_nodes:
            selected_nodes.append(cand)
            selected_set.add(cand)
        else:
            truncated_by_node_limit = True

    graph = nx.MultiDiGraph()
    has_unexpanded_reference_nodes = False

    for node_txid in selected_nodes:
        if node_txid in parsed_map:
            p = parsed_map[node_txid]
            graph.add_node(
                node_txid,
                txid=node_txid,
                is_center=(node_txid == clean_center),
                fetched_full_tx=True,
                is_confirmed=p["is_confirmed"],
                confirmation_status=p["confirmation_status"],
                block_height=p["block_height"],
                is_coinbase=p["is_coinbase"],
                input_count=p["input_count"],
                output_count=p["output_count"],
                total_output_sats=p["total_output_sats"],
                fee_sats=p["fee_sats"],
            )
        else:
            has_unexpanded_reference_nodes = True
            graph.add_node(
                node_txid,
                txid=node_txid,
                is_center=False,
                fetched_full_tx=False,
                is_confirmed=None,
                confirmation_status="Chưa tải chi tiết",
                block_height=None,
                is_coinbase=None,
                input_count=None,
                output_count=None,
                total_output_sats=None,
                fee_sats=None,
            )

    for src_id, dst_id, vout_idx, val_sats, ev_type, spend_vin in candidate_links:
        if src_id in selected_set and dst_id in selected_set:
            _upsert_utxo_edge(
                graph,
                source_txid=src_id,
                target_txid=dst_id,
                spent_vout_index=vout_idx,
                value_sats=val_sats,
                evidence_source=ev_type,
                spending_vin_index=spend_vin,
            )

    # Compute hop distances on undirected projection from center_txid
    undirected = graph.to_undirected()
    lengths = nx.single_source_shortest_path_length(undirected, clean_center)
    for n_id in list(graph.nodes()):
        if n_id not in lengths and n_id != clean_center:
            # Remove disconnected nodes if any were passed in raw_transactions without UTXO linkage
            graph.remove_node(n_id)
        else:
            graph.nodes[n_id]["hop_distance"] = int(lengths.get(n_id, 0))

    reasons: List[str] = list(upstream_reasons or [])
    if truncated_by_node_limit and "max_nodes_reached" not in reasons:
        reasons.append("max_nodes_reached")
    if has_unexpanded_reference_nodes and "unexpanded_utxo_references" not in reasons:
        reasons.append("unexpanded_utxo_references")
    if not outspends_map.get(clean_center) and parsed_map[clean_center]["output_count"] > 0:
        if clean_center not in outspends_map and "outspends_unavailable" not in reasons:
            reasons.append("outspends_unavailable")

    is_incomplete = bool(upstream_incomplete or truncated_by_node_limit or has_unexpanded_reference_nodes or len(reasons) > 0)
    graph.graph["center_txid"] = clean_center
    graph.graph["max_nodes"] = bounded_max_nodes
    graph.graph["is_incomplete"] = is_incomplete
    graph.graph["incomplete_reasons"] = reasons
    graph.graph["incomplete_notice"] = (
        "Đồ thị chưa đầy đủ do giới hạn dữ liệu/API (đang lấy mẫu có giới hạn tối đa {} nút để đảm bảo hiệu năng và hạn mức truy vấn).".format(
            bounded_max_nodes
        )
        if is_incomplete
        else "Đồ thị UTXO cục bộ đầy đủ trong phạm vi truy vấn hiện tại."
    )

    return graph


def _compute_directed_utxo_layout(graph: nx.MultiDiGraph, center_txid: str) -> Dict[str, Tuple[float, float]]:
    """Arrange UTXO graph left-to-right (inputs on left, center at 0, spenders on right)."""
    if len(graph.nodes) <= 1:
        return {center_txid: (0.0, 0.0)}

    layers: Dict[int, List[str]] = {-2: [], -1: [], 0: [center_txid], 1: [], 2: []}
    predecessors_1 = set(graph.predecessors(center_txid))
    successors_1 = set(graph.successors(center_txid))

    for node in sorted(graph.nodes()):
        if node == center_txid:
            continue
        if node in predecessors_1 and node not in successors_1:
            layers[-1].append(node)
        elif node in successors_1 and node not in predecessors_1:
            layers[1].append(node)
        elif node in predecessors_1 and node in successors_1:
            layers[1].append(node)
        else:
            # 2-hop node: check if it feeds into a -1 node or spends from a +1 node
            if any(graph.has_edge(node, p) for p in predecessors_1):
                layers[-2].append(node)
            else:
                layers[2].append(node)

    positions: Dict[str, Tuple[float, float]] = {center_txid: (0.0, 0.0)}
    for layer_idx, nodes in layers.items():
        if layer_idx == 0 or not nodes:
            continue
        count = len(nodes)
        x_coord = float(layer_idx) * 1.45
        for i, n_id in enumerate(nodes):
            if count == 1:
                y_coord = 0.0
            else:
                y_coord = 1.25 - (2.5 * i / float(count - 1))
            # Slight deterministic stagger to prevent overlapping arrows across layers
            stagger = ((i % 2) - 0.5) * 0.08 if count > 2 else 0.0
            positions[n_id] = (x_coord + stagger, y_coord)

    return positions


def build_utxo_plotly_figure(graph: nx.MultiDiGraph, center_txid: str) -> go.Figure:
    """Create an interactive Dark FinTech Plotly + NetworkX figure for a real UTXO transaction graph."""
    clean_center = validate_txid(center_txid)
    positions = _compute_directed_utxo_layout(graph, clean_center)

    fig = go.Figure()

    # Aggregate parallel outpoint edges between each pair (u, v) for clean visual arrows + rich hover
    pair_edges: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for u, v, _, data in graph.edges(keys=True, data=True):
        pair_edges.setdefault((u, v), []).append(data)

    edge_mid_x: List[float] = []
    edge_mid_y: List[float] = []
    edge_hover_texts: List[str] = []

    for (u, v), items in pair_edges.items():
        sx, sy = positions[u]
        tx, ty = positions[v]
        is_incident_center = (u == clean_center or v == clean_center)
        line_color = "rgba(245, 158, 11, 0.78)" if is_incident_center else "rgba(56, 189, 248, 0.52)"
        line_width = min(4.2, 1.8 + 0.55 * len(items)) if is_incident_center else 1.5

        fig.add_trace(
            go.Scatter(
                x=[sx, tx],
                y=[sy, ty],
                mode="lines",
                line={"color": line_color, "width": line_width},
                hoverinfo="skip",
                showlegend=False,
            )
        )

        # Directed arrow annotation showing UTXO flow (Source TX -> Spending TX)
        fig.add_annotation(
            x=tx,
            y=ty,
            ax=sx,
            ay=sy,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.15,
            arrowwidth=max(1.2, line_width * 0.75),
            arrowcolor=line_color,
            standoff=14,
            startstandoff=12,
        )

        outpoint_lines = []
        known_sats_sum = 0
        all_sats_known = True
        evidence_set = set()
        for item in sorted(items, key=lambda d: int(d.get("spent_vout_index", 0))):
            vout_i = item.get("spent_vout_index")
            v_sats = item.get("value_sats")
            ev = item.get("evidence_type", "utxo")
            evidence_set.add(str(ev))
            if v_sats is not None:
                known_sats_sum += int(v_sats)
                outpoint_lines.append("• vout #{}: {} ({:,} sats)".format(vout_i, format_btc_display(v_sats), int(v_sats)))
            else:
                all_sats_known = False
                outpoint_lines.append("• vout #{}: Giá trị chưa tải".format(vout_i))

        total_line = (
            format_btc_display(known_sats_sum)
            if all_sats_known
            else "Một phần chưa xác định"
        )
        hover_html = (
            "<b>Liên kết chi tiêu UTXO (Có chứng cứ trực tiếp)</b><br>"
            "Nguồn tạo UTXO: {}…{}<br>"
            "Giao dịch tiêu thụ: {}…{}<br>"
            "Số outpoint sử dụng: {}<br>"
            "Tổng giá trị cạnh: {}<br>"
            "Bằng chứng: {}<br>"
            "{}"
        ).format(
            u[:10], u[-8:],
            v[:10], v[-8:],
            len(items),
            total_line,
            ", ".join(sorted(evidence_set)),
            "<br>".join(outpoint_lines[:6]) + ("<br>…" if len(outpoint_lines) > 6 else ""),
        )
        edge_mid_x.append((sx + tx) * 0.5)
        edge_mid_y.append((sy + ty) * 0.5)
        edge_hover_texts.append(hover_html)

    if edge_mid_x:
        fig.add_trace(
            go.Scatter(
                x=edge_mid_x,
                y=edge_mid_y,
                mode="markers",
                marker={"size": 11, "color": "rgba(34, 211, 238, 0.16)", "line": {"width": 1, "color": "rgba(34, 211, 238, 0.45)"}},
                hovertext=edge_hover_texts,
                hoverinfo="text",
                name="Liên kết UTXO",
                showlegend=False,
            )
        )

    # Group nodes by neutral on-chain status (NEVER Illicit/Licit!)
    groups = [
        ("center", "Giao dịch đang tra cứu (Trung tâm)", "#F59E0B", 28),
        ("confirmed", "Giao dịch liên kết (Đã xác nhận)", "#38BDF8", 18),
        ("unconfirmed", "Giao dịch liên kết (Mempool / Chưa xác nhận)", "#A855F7", 18),
        ("reference", "Tham chiếu UTXO (Chưa tải chi tiết)", "#64748B", 15),
    ]

    for group_key, group_label, color, marker_size in groups:
        xs, ys, labels, hovers = [], [], [], []
        for n_id, attrs in graph.nodes(data=True):
            is_center = bool(attrs.get("is_center"))
            fetched = bool(attrs.get("fetched_full_tx"))
            confirmed = attrs.get("is_confirmed")

            if is_center:
                bucket = "center"
            elif not fetched:
                bucket = "reference"
            elif confirmed is True:
                bucket = "confirmed"
            else:
                bucket = "unconfirmed"

            if bucket != group_key:
                continue

            nx_x, nx_y = positions[n_id]
            xs.append(nx_x)
            ys.append(nx_y)
            short_id = "{}…{}".format(n_id[:6], n_id[-6:])
            labels.append("★ {}".format(short_id) if is_center else short_id)

            status_str = attrs.get("confirmation_status") or "Chưa tải chi tiết"
            b_height = attrs.get("block_height")
            height_str = "{:,}".format(b_height) if isinstance(b_height, int) else "Chưa có"
            in_cnt = attrs.get("input_count")
            out_cnt = attrs.get("output_count")
            io_str = "{} vào / {} ra".format(in_cnt, out_cnt) if in_cnt is not None else "Chưa tải"
            out_sats = attrs.get("total_output_sats")
            out_str = format_btc_display(out_sats) if out_sats is not None else "Chưa tải"

            hovers.append(
                (
                    "<b>TXID:</b> {}<br>"
                    "<b>Vai trò:</b> {}<br>"
                    "<b>Trạng thái khối:</b> {} (Block: {})<br>"
                    "<b>Cấu trúc UTXO:</b> {}<br>"
                    "<b>Tổng đầu ra:</b> {}<br>"
                    "<b>Bậc đồ thị quan sát:</b> {} cạnh vào / {} cạnh ra"
                ).format(
                    n_id,
                    group_label,
                    status_str,
                    height_str,
                    io_str,
                    out_str,
                    graph.in_degree(n_id),
                    graph.out_degree(n_id),
                )
            )

        if xs:
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="markers+text",
                    name=group_label,
                    text=labels,
                    textposition="top center",
                    textfont={"size": 11, "color": "#F8FAFC"},
                    marker={
                        "size": marker_size,
                        "color": color,
                        "line": {"color": "#FFFFFF" if group_key == "center" else "#0F172A", "width": 2.2 if group_key == "center" else 1.3},
                    },
                    hovertext=hovers,
                    hoverinfo="text",
                )
            )

    fig.update_layout(
        template="plotly_dark",
        height=490,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11, 14, 24, 0.72)",
        margin={"l": 18, "r": 18, "t": 28, "b": 42},
        font={"family": "Plus Jakarta Sans, Inter, Segoe UI, sans-serif", "color": "#E2E8F0", "size": 12},
        legend={"orientation": "h", "y": -0.12, "x": 0.0, "font": {"size": 11, "color": "#CBD5E1"}},
        hoverlabel={"bgcolor": "#0F172A", "bordercolor": "#F59E0B", "font": {"color": "#F8FAFC", "size": 12}},
        xaxis={"visible": False, "range": [-3.4, 3.4]},
        yaxis={"visible": False, "range": [-1.75, 1.75]},
    )
    return fig
