import math

from pyvis.network import Network
import plotly.graph_objects as go

from web.data_service import label_name


COLORS = {"Licit": "#22C55E", "Illicit": "#EF4444", "Unknown": "#94A3B8"}
PRIMARY_CYAN = "#22D3EE"


def extract_subgraph_nodes(center_id, edges, tx_to_node, max_hops=1, max_nodes=100):
    """Extract a deterministic k-hop neighborhood around center_id using vectorized edge filtering.

    Returns:
        center (int): Node index of center_id.
        selected (set[int]): Selected node indices within max_nodes limit.
        hop_map (dict[int, int]): Distance (0, 1, or 2 hops) from center node.
        degree (int): Direct (1-hop) degree of center node.
        total_discovered (int): Total unique nodes in the k-hop neighborhood before truncation.
        truncated (bool): True if the k-hop neighborhood exceeded max_nodes.
    """
    center_id = int(center_id)
    if center_id not in tx_to_node:
        raise KeyError("Transaction ID không tồn tại trong dữ liệu.")
    hop_count = max(1, min(int(max_hops), 2))
    node_limit = max(1, min(int(max_nodes), 300))
    center = int(tx_to_node[center_id])

    src_col = edges["txId1"]
    dst_col = edges["txId2"]

    # 1-hop neighbors (incoming + outgoing)
    mask_1 = (src_col == center) | (dst_col == center)
    edges_1 = edges[mask_1]
    neighbors_1 = (
        set(edges_1["txId1"].astype(int).tolist())
        | set(edges_1["txId2"].astype(int).tolist())
    ) - {center}
    degree = len(neighbors_1)

    selected = {center}
    hop_map = {center: 0}
    frontier = {center}
    truncated = False
    all_discovered = {center} | neighbors_1

    for hop in range(1, hop_count + 1):
        if hop == 1:
            next_frontier = set(neighbors_1)
        else:
            mask_k = src_col.isin(frontier) | dst_col.isin(frontier)
            edges_k = edges[mask_k]
            next_frontier = (
                set(edges_k["txId1"].astype(int).tolist())
                | set(edges_k["txId2"].astype(int).tolist())
            )
            all_discovered.update(next_frontier)
            next_frontier -= selected

        remaining = max(0, node_limit - len(selected))
        ordered_candidates = sorted(next_frontier)
        if len(ordered_candidates) > remaining:
            truncated = True
        chosen = ordered_candidates[:remaining]
        for n in chosen:
            hop_map[n] = hop
        frontier = set(chosen)
        selected.update(frontier)
        if not frontier:
            break

    return center, selected, hop_map, degree, len(all_discovered), truncated


def center_direction_degrees(center_node, edges):
    """Return (in_degree, out_degree) of center_node in the directed Elliptic graph."""
    in_deg = int((edges["txId2"] == int(center_node)).sum())
    out_deg = int((edges["txId1"] == int(center_node)).sum())
    return in_deg, out_deg


def build_transaction_graph(center_id, transactions, edges, tx_to_node,
                            max_hops=1, max_nodes=100):
    """Build a bounded directed neighborhood with deterministic node limiting.

    Neighbor discovery follows both incoming and outgoing incident edges, while
    rendered edges always retain the source-to-target direction from the dataset.
    """
    center, selected, hop_map, degree, _, truncated = extract_subgraph_nodes(
        center_id, edges, tx_to_node, max_hops=max_hops, max_nodes=max_nodes
    )

    tx_by_node = transactions.set_index("node_index", drop=False)
    network = Network(
        height="575px",
        width="100%",
        directed=True,
        bgcolor="#07101E",
        font_color="#E2E8F0",
        notebook=False,
        cdn_resources="in_line",
    )
    network.set_options("""
    {"interaction":{"hover":true,"navigationButtons":true,"keyboard":true,"zoomView":true,"dragView":true,"dragNodes":true,"tooltipDelay":60},
     "physics":{"stabilization":{"iterations":180},"barnesHut":{"gravitationalConstant":-4400,"springLength":130,"springConstant":0.04,"damping":0.14}},
     "edges":{"arrows":{"to":{"enabled":true,"scaleFactor":0.58}},"color":{"color":"#3B526E","highlight":"#22D3EE","hover":"#67E8F9"},"width":1.6,"smooth":{"type":"dynamic"}},
     "nodes":{"font":{"size":12,"face":"JetBrains Mono, Inter, Segoe UI, monospace","color":"#F1F5F9","strokeWidth":3,"strokeColor":"#060D1A"},"borderWidth":2,"shadow":{"enabled":true,"color":"rgba(0,0,0,0.55)","size":10,"x":0,"y":3}}}
    """)

    for node in sorted(selected):
        row = tx_by_node.loc[node]
        tx_id = int(row["txId"])
        name = label_name(row["label"])
        display_name = {
            "Licit": "Hợp lệ (Licit)",
            "Illicit": "Bất hợp pháp (Illicit)",
            "Unknown": "Chưa xác định (Unknown)",
        }[name]
        hop_dist = hop_map.get(node, 1)
        role_text = "Giao dịch trung tâm (0-hop)" if node == center else "{}-hop neighbor".format(hop_dist)
        tooltip = (
            "Transaction ID: {}\n"
            "Nhãn dữ liệu: {}\n"
            "Time Step: {}\n"
            "Vị trí đồ thị: {}"
        ).format(tx_id, display_name, int(row["time_step"]), role_text)

        is_center = (node == center)
        node_bg = PRIMARY_CYAN if is_center else COLORS[name]
        node_border = "#FFFFFF" if is_center else COLORS[name]

        network.add_node(
            int(node),
            label="★ {}".format(tx_id) if is_center else str(tx_id),
            title=tooltip,
            shape="dot",
            color={
                "background": node_bg,
                "border": node_border,
                "highlight": {"background": node_bg, "border": "#22D3EE"},
                "hover": {"background": node_bg, "border": "#67E8F9"},
            },
            borderWidth=4 if is_center else 1.8,
            size=31 if is_center else (20 if hop_dist == 1 else 14),
        )

    visible_edges = edges[
        edges["txId1"].isin(selected) & edges["txId2"].isin(selected)
    ]
    for source, target in visible_edges[["txId1", "txId2"]].itertuples(index=False, name=None):
        is_incident_center = (int(source) == center or int(target) == center)
        network.add_edge(
            int(source),
            int(target),
            width=2.4 if is_incident_center else 1.3,
            color="#22D3EE" if is_incident_center else "#3B526E",
        )
    html = network.generate_html(notebook=False)
    # Inject sleek dark FinTech canvas styling and tooltip theme into PyVis HTML
    custom_style = """
    <style>
      body, html { margin: 0 !important; padding: 0 !important; background: #07101E !important; overflow: hidden; }
      #mynetwork {
        border: 1px solid #1E3A5F !important;
        border-radius: 12px !important;
        background:
          radial-gradient(circle at 50% 45%, rgba(34, 211, 238, 0.07), transparent 60%),
          linear-gradient(rgba(30, 58, 95, 0.18) 1px, transparent 1px),
          linear-gradient(90deg, rgba(30, 58, 95, 0.18) 1px, transparent 1px),
          #07101E !important;
        background-size: 100% 100%, 28px 28px, 28px 28px, 100% 100% !important;
      }
      div.vis-tooltip {
        background: rgba(9, 21, 40, 0.96) !important;
        border: 1px solid #22D3EE !important;
        border-radius: 8px !important;
        color: #F1F5F9 !important;
        font-family: "JetBrains Mono", Inter, Segoe UI, sans-serif !important;
        font-size: 12px !important;
        padding: 8px 11px !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55) !important;
        white-space: pre-line !important;
      }
      div.vis-network div.vis-navigation div.vis-button {
        background-color: rgba(15, 34, 60, 0.85) !important;
        border: 1px solid #284C73 !important;
        border-radius: 7px !important;
      }
      div.vis-network div.vis-navigation div.vis-button:hover {
        box-shadow: 0 0 10px rgba(34, 211, 238, 0.45) !important;
        border-color: #22D3EE !important;
      }
    </style>
    """
    if "</head>" in html:
        html = html.replace("</head>", custom_style + "</head>", 1)
    return html, len(selected), len(visible_edges), degree, truncated


def build_transaction_graph_3d(center_id, transactions, edges, tx_to_node,
                               max_hops=1, max_nodes=100):
    """Create an interactive 3D view of a real, directed Elliptic subgraph.

    Node coordinates are a deterministic visual layout by hop distance; they
    are not features from the dataset. Real time steps appear in the hover
    details. Edges retain source-to-target direction; animated particles travel
    from each real source transaction to its real target transaction.
    """
    center, selected, hop_map, degree, total_discovered, truncated = extract_subgraph_nodes(
        center_id, edges, tx_to_node, max_hops=max_hops, max_nodes=max_nodes
    )
    tx_by_node = transactions.set_index("node_index", drop=False)
    rows = {node: tx_by_node.loc[node] for node in selected}
    center_step = int(rows[center]["time_step"])

    # Arrange real nodes in deterministic 3D shells by hop distance. The
    # coordinates are only a visual layout; actual time steps remain in hover.
    positions = {center: (0.0, 0.0, 0.0)}
    for hop in (1, 2):
        hop_nodes = sorted(node for node in selected if hop_map.get(node) == hop)
        count = max(len(hop_nodes), 1)
        for idx, node in enumerate(hop_nodes):
            vertical = 1.0 - (2.0 * (idx + 0.5) / count)
            planar = math.sqrt(max(0.0, 1.0 - vertical * vertical))
            angle = (2.399963229728653 * idx) + (hop * 0.45)
            radius = 1.25 * hop
            time_offset = (int(rows[node]["time_step"]) - center_step) * 0.06
            positions[node] = (
                radius * planar * math.cos(angle),
                radius * planar * math.sin(angle),
                radius * vertical + time_offset,
            )

    visible_edges = edges[
        edges["txId1"].isin(selected) & edges["txId2"].isin(selected)
    ]
    edge_groups = {"center": [[], [], []], "other": [[], [], []]}
    directed_segments = []
    for source, target in visible_edges[["txId1", "txId2"]].itertuples(index=False, name=None):
        source, target = int(source), int(target)
        sx, sy, sz = positions[source]
        tx, ty, tz = positions[target]
        group = "center" if source == center or target == center else "other"
        xs, ys, zs = edge_groups[group]
        xs.extend([sx, tx, None])
        ys.extend([sy, ty, None])
        zs.extend([sz, tz, None])
        directed_segments.append((sx, sy, sz, tx, ty, tz, group == "center"))

    fig = go.Figure()
    for group, color, width, name in [
        ("other", "#514B83", 1.5, "Cạnh có hướng"),
        ("center", PRIMARY_CYAN, 3.0, "Cạnh nối với giao dịch trung tâm"),
    ]:
        xs, ys, zs = edge_groups[group]
        if xs:
            fig.add_trace(go.Scatter3d(
                x=xs, y=ys, z=zs, mode="lines", name=name,
                line={"color": color, "width": width}, hoverinfo="skip",
                showlegend=False,
            ))

    # A moving, glowing particle on every directed edge communicates flow
    # without arrowheads. The particle starts at txId1 and travels to txId2.
    # Animation is an optional Plotly control so users can pause the current.
    pulse_trace_index = len(fig.data)
    pulse_x, pulse_y, pulse_z, pulse_colors, pulse_custom = [], [], [], [], []
    for sx, sy, sz, tx, ty, tz, is_center_edge in directed_segments:
        pulse_x.append(sx)
        pulse_y.append(sy)
        pulse_z.append(sz)
        pulse_colors.append(PRIMARY_CYAN if is_center_edge else "#A78BFA")
        pulse_custom.append(["Dòng giao dịch: txId1 → txId2"])
    if pulse_x:
        fig.add_trace(go.Scatter3d(
            x=pulse_x, y=pulse_y, z=pulse_z, mode="markers",
            marker={"size": 4.2, "color": pulse_colors, "opacity": 0.98,
                    "line": {"color": "#F8FAFC", "width": 0.6}},
            customdata=pulse_custom, hoverinfo="skip", showlegend=False,
            name="Dòng giao dịch đang chạy",
        ))

        frames = []
        frame_count = 24
        for frame_index in range(frame_count):
            progress = frame_index / float(frame_count)
            frames.append(go.Frame(
                name="flow-{}".format(frame_index),
                traces=[pulse_trace_index],
                data=[go.Scatter3d(
                    x=[sx + (tx - sx) * progress for sx, _, _, tx, _, _, _ in directed_segments],
                    y=[sy + (ty - sy) * progress for _, sy, _, _, ty, _, _ in directed_segments],
                    z=[sz + (tz - sz) * progress for _, _, sz, _, _, tz, _ in directed_segments],
                )],
            ))
        fig.frames = frames

    class_order = [("Licit", "Hợp lệ (Licit)"),
                    ("Illicit", "Bất hợp pháp (Illicit)"),
                    ("Unknown", "Chưa xác định (Unknown)")]
    for class_name, display_name in class_order:
        nodes = [node for node in selected
                 if node != center and label_name(rows[node]["label"]) == class_name]
        if not nodes:
            continue
        node_customdata = [
            [int(rows[node]["txId"]), int(rows[node]["time_step"]), hop_map[node]]
            for node in nodes
        ]
        node_x = [positions[node][0] for node in nodes]
        node_y = [positions[node][1] for node in nodes]
        node_z = [positions[node][2] for node in nodes]
        # A translucent halo gives each real node a restrained cosmic glow.
        # It is a styling layer at identical coordinates, not an extra node.
        fig.add_trace(go.Scatter3d(
            x=node_x, y=node_y, z=node_z, mode="markers", name=display_name + " halo",
            marker={"size": 14, "color": COLORS[class_name], "opacity": 0.12},
            customdata=node_customdata, hoverinfo="skip", showlegend=False,
        ))
        fig.add_trace(go.Scatter3d(
            x=node_x, y=node_y, z=node_z,
            mode="markers", name=display_name,
            marker={"size": 6.5, "color": COLORS[class_name],
                    "line": {"color": "#DCE8F5", "width": 1}},
            customdata=node_customdata,
            showlegend=False,
            hovertemplate=("Mã giao dịch: %{{customdata[0]}}<br>"
                           "Nhãn: {}<br>Mốc thời gian: %{{customdata[1]}}<br>"
                           "Khoảng cách: %{{customdata[2]}} hop<extra></extra>").format(display_name),
        ))

    center_row = rows[center]
    center_customdata = [[int(center_row["txId"]), int(center_row["time_step"]), 0]]
    fig.add_trace(go.Scatter3d(
        x=[positions[center][0]], y=[positions[center][1]], z=[positions[center][2]],
        mode="markers", name="Giao dịch trung tâm halo",
        marker={"size": 20, "color": PRIMARY_CYAN, "opacity": 0.14},
        customdata=center_customdata, hoverinfo="skip", showlegend=False,
    ))
    fig.add_trace(go.Scatter3d(
        x=[positions[center][0]], y=[positions[center][1]], z=[positions[center][2]],
        mode="markers+text", text=["★ {}".format(int(center_row["txId"]))],
        textposition="top center", name="Giao dịch đang chọn",
        marker={"size": 13, "color": PRIMARY_CYAN,
                "line": {"color": "#FFFFFF", "width": 2}},
        customdata=center_customdata,
        showlegend=False,
        hovertemplate=("Mã giao dịch: %{{customdata[0]}}<br>"
                       "Nhãn: {}<br>Mốc thời gian: %{{customdata[1]}}<br>"
                       "Nút trung tâm<extra></extra>").format(
                           {"Licit": "Hợp lệ (Licit)", "Illicit": "Bất hợp pháp (Illicit)",
                            "Unknown": "Chưa xác định (Unknown)"}[label_name(center_row["label"])]),
    ))

    fig.update_layout(
        template="plotly_dark", height=650,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 0, "r": 0, "t": 12, "b": 0},
        font={"family": "Inter, Segoe UI, Arial, sans-serif", "color": "#E2E8F0"},
        showlegend=False,
        hoverlabel={"bgcolor": "#0B1A2E", "bordercolor": PRIMARY_CYAN,
                    "font": {"color": "#F1F5F9"}},
        scene={
            "bgcolor": "#030816",
            "aspectmode": "data",
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "zaxis": {"visible": False},
            "camera": {"eye": {"x": 1.55, "y": 1.55, "z": 1.2}},
            "dragmode": "orbit",
        },
        clickmode="event+select",
        updatemenus=([{
            "type": "buttons", "direction": "left", "showactive": False,
            "x": 0.01, "y": 0.02, "xanchor": "left", "yanchor": "bottom",
            "bgcolor": "rgba(10,24,43,.86)", "bordercolor": "#24415F",
            "font": {"color": "#D8E8F6", "size": 11},
            "buttons": [
                {"label": "▶ Chạy dòng giao dịch", "method": "animate",
                 "args": [None, {"frame": {"duration": 90, "redraw": True},
                                  "transition": {"duration": 0}, "fromcurrent": True,
                                  "mode": "immediate"}]},
                {"label": "Ⅱ Dừng", "method": "animate",
                 "args": [[None], {"frame": {"duration": 0, "redraw": False},
                                    "transition": {"duration": 0}, "mode": "immediate"}]},
            ],
        }] if directed_segments else []),
        uirevision="elliptic-{}-{}".format(int(center_id), int(max_hops)),
    )
    return fig, len(selected), len(visible_edges), degree, truncated, total_discovered


def build_transaction_graph_3d_html(center_id, transactions, edges, tx_to_node,
                                    max_hops=1, max_nodes=100, center_prediction=None,
                                    node_predictions=None):
    """Build a self-contained, clickable 3D canvas with continuous edge flow.

    Streamlit's Plotly selection event is inconsistent for Scatter3d clicks.
    This canvas keeps node picking and its details panel in the same iframe,
    while drawing only real Elliptic nodes and directed edges.
    """
    import json

    center, selected, hop_map, degree, total_discovered, truncated = extract_subgraph_nodes(
        center_id, edges, tx_to_node, max_hops=max_hops, max_nodes=max_nodes
    )
    tx_by_node = transactions.set_index("node_index", drop=False)
    center_step = int(tx_by_node.loc[center, "time_step"])
    positions = {center: (0.0, 0.0, 0.0)}
    for hop in (1, 2):
        hop_nodes = sorted(node for node in selected if hop_map.get(node) == hop)
        count = max(len(hop_nodes), 1)
        for idx, node in enumerate(hop_nodes):
            vertical = 1.0 - (2.0 * (idx + 0.5) / count)
            planar = math.sqrt(max(0.0, 1.0 - vertical * vertical))
            angle = (2.399963229728653 * idx) + (hop * 0.45)
            radius = 1.25 * hop
            time_offset = (int(tx_by_node.loc[node, "time_step"]) - center_step) * 0.06
            positions[node] = (radius * planar * math.cos(angle),
                               radius * planar * math.sin(angle),
                               radius * vertical + time_offset)

    pred_map = {}
    if node_predictions:
        for k, v in node_predictions.items():
            if v is not None:
                pred_map[str(int(k))] = v
    center_tx_int = int(tx_by_node.loc[center, "txId"])
    if center_prediction and str(center_tx_int) not in pred_map:
        pred_map[str(center_tx_int)] = center_prediction

    node_records = []
    for node in sorted(selected):
        row = tx_by_node.loc[node]
        tx_id = int(row["txId"])
        class_name = label_name(row["label"])
        node_records.append({
            "id": tx_id, "index": int(node), "label": class_name,
            "step": int(row["time_step"]), "hop": int(hop_map.get(node, 0)),
            "center": node == center, "x": positions[node][0],
            "y": positions[node][1], "z": positions[node][2],
        })
    visible_edges = edges[
        edges["txId1"].isin(selected) & edges["txId2"].isin(selected)
    ]
    edge_records = []
    for source, target in visible_edges[["txId1", "txId2"]].itertuples(index=False, name=None):
        source, target = int(source), int(target)
        source_tx = int(tx_by_node.loc[source, "txId"])
        target_tx = int(tx_by_node.loc[target, "txId"])
        edge_records.append({"source": source_tx, "target": target_tx,
                             "central": source == center or target == center})
    payload = json.dumps({"nodes": node_records, "edges": edge_records,
                          "center_tx": center_tx_int,
                          "center_prediction": center_prediction,
                          "node_predictions": pred_map},
                         ensure_ascii=True, separators=(",", ":")).replace("</", "<\\/")

    template = r'''<!doctype html>
<html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}html,body{margin:0;padding:2px;background:transparent;color:#f8fafc;font-family:"Plus Jakarta Sans",Inter,"Segoe UI",Arial,sans-serif}
.shell{border:1px solid rgba(245,158,11,.28);border-radius:18px;overflow:hidden;background:#0b0c13;box-shadow:0 12px 32px rgba(0,0,0,.45)}
.topline{height:44px;padding:0 18px;display:flex;align-items:center;justify-content:space-between;background:linear-gradient(90deg,#141522,#0f101a);border-bottom:1px solid rgba(255,255,255,.08);font-size:12px;font-weight:700;color:#cbd5e1;letter-spacing:.04em}
.live{color:#fde68a;font-weight:700;display:flex;align-items:center;gap:6px}.live i{display:inline-block;width:8px;height:8px;border-radius:50%;background:#22c55e;box-shadow:0 0 10px #22c55e;animation:blink 1.2s infinite}@keyframes blink{50%{opacity:.35}}
canvas{display:block;width:100%;height:520px;touch-action:none;cursor:grab;background:radial-gradient(ellipse at 50% 47%,#17192b 0,#0d0e18 48%,#08090f 85%)}canvas:active{cursor:grabbing}
.hint{padding:9px 18px;border-top:1px solid rgba(255,255,255,.07);color:#94a3b8;font-size:11.5px;background:#0e1018;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}
.detail{margin:12px 14px 14px;border:1px solid rgba(255,255,255,.11);border-left:4px solid #f59e0b;border-radius:14px;background:linear-gradient(135deg,rgba(23,25,38,.98),rgba(13,14,22,.99));padding:14px 16px;box-shadow:0 8px 24px rgba(0,0,0,.35)}
.detail-head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:11px;flex-wrap:wrap}.title{font-size:11.5px;text-transform:uppercase;letter-spacing:.13em;color:#fbbf24;font-weight:800}.tags{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.tag{border:1px solid rgba(255,255,255,.15);border-radius:99px;padding:4px 11px;color:#e2e8f0;font-size:10.5px;font-weight:700;background:rgba(255,255,255,.04)}.status{font-weight:800;letter-spacing:.04em}
.grid{display:grid;grid-template-columns:1.5fr 1fr .9fr .8fr .8fr 1.45fr;gap:9px}.cell{padding:10px 11px;border-radius:10px;background:#10121c;border:1px solid rgba(255,255,255,.08);min-width:0}.k{display:block;color:#94a3b8;font-size:10.5px;font-weight:600;margin-bottom:6px;text-transform:uppercase;letter-spacing:.04em}.v{display:block;color:#ffffff;font-size:13.5px;font-weight:800;overflow-wrap:anywhere}.tx-select{display:block;width:100%;height:74px;overflow-y:auto;background:#090a10;color:#f8fafc;border:1px solid #2e334b;border-radius:8px;padding:4px;font:600 11.5px "JetBrains Mono",Consolas,monospace;outline:none}.tx-select:focus{border-color:#f59e0b;box-shadow:0 0 0 1px rgba(245,158,11,.35)}.tx-select option{padding:4px 6px;background:#090a10;color:#cbd5e1;border-radius:4px}.tx-select option:checked{background:rgba(245,158,11,.24);color:#fde68a;font-weight:700}.note{margin-top:10px;padding-top:8px;border-top:1px solid rgba(255,255,255,.06);color:#94a3b8;font-size:11px;line-height:1.5}
@media(max-width:720px){canvas{height:420px}.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.detail{margin:8px;padding:10px}}
</style></head><body><div class="shell">
<div class="topline"><span>⚡ KHÔNG GIAN MẠNG LƯỚI 3D · DÒNG TIỀN CHUYỂN ĐỘNG THEO CHIỀU GIAO DỊCH</span><span class="live"><i></i>MÔ PHỎNG LUỒNG TIỀN TRỰC TIẾP</span></div>
<canvas id="space"></canvas><div class="hint"><span>🖱️ Kéo chuột để xoay 360° · Cuộn để thu phóng · Bấm vào bất kỳ điểm cầu nào để xem hồ sơ và kết quả GNN bên dưới</span><span>✨ Hạt sáng chạy từ Nguồn chuyển (txId1) → Đích nhận (txId2)</span></div>
<section class="detail" id="detail" aria-live="polite"><div class="detail-head"><span class="title">📌 THÔNG TIN NODE ĐƯỢC CHỌN &amp; PHÁN QUYẾT AI</span><span class="tags"><span class="tag" id="role">Giao dịch trung tâm</span><span class="tag status" id="status">ĐANG TẢI...</span></span></div>
<div class="grid"><div class="cell"><span class="k">Chọn Transaction ID · cuộn danh sách</span><select class="tx-select" id="tx-select" size="4" aria-label="Chọn Transaction ID"></select></div>
<div class="cell"><span class="k">Nhãn gốc Elliptic</span><span class="v" id="label">—</span></div>
<div class="cell"><span class="k">Time step &amp; Khoảng cách</span><span class="v" id="step">—</span></div>
<div class="cell"><span class="k">📥 Cạnh đi vào (←)</span><span class="v" id="incoming">—</span></div>
<div class="cell"><span class="k">📤 Cạnh đi ra (→)</span><span class="v" id="outgoing">—</span></div>
<div class="cell"><span class="k">🤖 Kết quả GNN suy luận</span><span class="v" id="ai">—</span></div></div>
<div class="note" id="note">Dòng sáng chuyển động theo cạnh thật txId1 → txId2. Bấm vào bất kỳ nút nào trên đồ thị 3D hoặc chọn trong danh sách bên trái để xem điểm rủi ro GNN của nút đó.</div></section></div>
<script>
const data=__PAYLOAD__, canvas=document.getElementById('space'), ctx=canvas.getContext('2d');
const palette={Licit:'#22c55e',Illicit:'#ef4444',Unknown:'#94a3b8'};
const txById=new Map(data.nodes.map(n=>[n.id,n]));
const inDeg=new Map(),outDeg=new Map();data.edges.forEach(e=>{outDeg.set(e.source,(outDeg.get(e.source)||0)+1);inDeg.set(e.target,(inDeg.get(e.target)||0)+1)});
let yaw=-.35,pitch=.22,zoom=1,drag=null,projected=new Map(),dpr=1,w=0,h=0,selectedId=null;
function resize(){const r=canvas.getBoundingClientRect();dpr=Math.min(window.devicePixelRatio||1,2);w=r.width;h=r.height;canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);ctx.setTransform(dpr,0,0,dpr,0,0)}
new ResizeObserver(resize).observe(canvas);resize();
function project(n){const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);let x=n.x*cy-n.y*sy,y=n.x*sy+n.y*cy,z=n.z;const yy=y*cp-z*sp,zz=y*sp+z*cp;const scale=Math.min(w,h)*.235*zoom/(1+zz*.095);return{x:w*.5+x*scale,y:h*.49-yy*scale,z:zz,scale}}
function draw(time){ctx.clearRect(0,0,w,h);
for(let i=0;i<55;i++){const x=(i*173.31%997)/997*w,y=(i*317.17%991)/991*h;ctx.fillStyle='rgba(245,158,11,'+(.10+(i%4)*.04)+')';ctx.fillRect(x,y,1.2,1.2)}
projected.clear();data.nodes.forEach(n=>projected.set(n.id,project(n)));
data.edges.forEach(e=>{const a=projected.get(e.source),b=projected.get(e.target);if(!a||!b)return;ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.strokeStyle=e.central?'rgba(245,158,11,.38)':'rgba(168,85,247,.22)';ctx.lineWidth=e.central?1.8:1.1;ctx.shadowBlur=e.central?8:0;ctx.shadowColor='#f59e0b';ctx.stroke();ctx.shadowBlur=0});
data.edges.forEach((e,i)=>{const a=projected.get(e.source),b=projected.get(e.target);if(!a||!b)return;const p=((time/1250+i*.173)%1+1)%1,x=a.x+(b.x-a.x)*p,y=a.y+(b.y-a.y)*p;const c=e.central?'#fbbf24':'#c084fc';ctx.beginPath();ctx.arc(x,y,e.central?3.6:2.8,0,Math.PI*2);ctx.fillStyle=c;ctx.shadowBlur=e.central?15:11;ctx.shadowColor=c;ctx.fill();ctx.shadowBlur=0});
const ordered=[...data.nodes].sort((a,b)=>projected.get(a.id).z-projected.get(b.id).z);
ordered.forEach(n=>{const p=projected.get(n.id),isSel=(n.id===selectedId),color=n.center?'#22d3ee':palette[n.label]||palette.Unknown,r=n.center?11:(isSel?9.2:(n.hop===1?7.8:6.4));ctx.beginPath();ctx.arc(p.x,p.y,r*1.95,0,Math.PI*2);ctx.fillStyle=n.center?'rgba(34,211,238,.14)':(isSel?'rgba(245,158,11,.22)':color+'22');ctx.fill();ctx.beginPath();ctx.arc(p.x,p.y,r,0,Math.PI*2);ctx.fillStyle=color;ctx.shadowBlur=n.center||isSel?20:10;ctx.shadowColor=isSel?'#f59e0b':color;ctx.fill();ctx.shadowBlur=0;ctx.strokeStyle=isSel?'#fbbf24':(n.center?'#ffffff':'rgba(248,250,252,.88)');ctx.lineWidth=n.center||isSel?2.4:1.1;ctx.stroke();if(n.center||isSel){ctx.font='700 12px "Plus Jakarta Sans",Inter,sans-serif';ctx.fillStyle=isSel&&!n.center?'#fde68a':'#f0fdfa';ctx.fillText((n.center?'★ ':'◉ ')+n.id,p.x+14,p.y-12)}});
requestAnimationFrame(draw)}requestAnimationFrame(draw);
function pick(x,y){let found=null,best=24;for(const n of data.nodes){const p=projected.get(n.id);if(!p)continue;const d=Math.hypot(x-p.x,y-p.y);if(d<best){best=d;found=n}}return found}
function show(n){if(!n)return;selectedId=n.id;const chooser=document.getElementById('tx-select');chooser.value=String(n.id);const color=palette[n.label]||palette.Unknown;
const withholdingTest=(n.step>=35);
const labelMap={Licit:'Hợp lệ (Licit)',Illicit:'Bất hợp pháp (Illicit)',Unknown:'Chưa xác định (Unknown)'};
document.getElementById('label').textContent=withholdingTest?'Ẩn nhãn Test ('+(labelMap[n.label]||n.label)+')':(labelMap[n.label]||'Unknown');
document.getElementById('step').textContent='Step '+String(n.step)+' · '+n.hop+'-hop';
document.getElementById('incoming').textContent=String(inDeg.get(n.id)||0)+' luồng';
document.getElementById('outgoing').textContent=String(outDeg.get(n.id)||0)+' luồng';
document.getElementById('role').textContent=n.center?'🎯 Giao dịch trung tâm':'🔗 Giao dịch lân cận ('+n.hop+'-hop)';
document.getElementById('role').style.color=n.center?'#fbbf24':color;
document.getElementById('role').style.borderColor=n.center?'#f59e0b':color;
document.getElementById('detail').style.borderLeftColor=n.center?'#f59e0b':color;
document.getElementById('label').style.color=color;
const ai=document.getElementById('ai'),status=document.getElementById('status');
const nodePred=(data.node_predictions&&data.node_predictions[String(n.id)])||(n.center?data.center_prediction:null);
if(nodePred){
  const pColor=palette[nodePred.label]||'#fbbf24';
  const pDisp=nodePred.label==='Illicit'?'Bất hợp pháp (Illicit)':'Hợp lệ (Licit)';
  ai.textContent=nodePred.model_name+': '+pDisp+' ('+(nodePred.probability*100).toFixed(2)+'%)';
  ai.style.color=pColor;
  status.textContent=nodePred.label==='Illicit'?'🚨 AI CẢNH BÁO: ILLICIT ('+(nodePred.probability*100).toFixed(1)+'%)':'🛡️ AI ĐÁNH GIÁ: LICIT ('+(nodePred.probability*100).toFixed(1)+'%)';
  status.style.color=pColor;
  status.style.borderColor=pColor;
  document.getElementById('note').textContent='✅ Đã chạy suy luận GNN trực tiếp cho giao dịch #'+n.id+' (Node #'+n.index+'): Mô hình '+nodePred.model_name+' chấm xác suất rủi ro Illicit là '+(nodePred.probability*100).toFixed(2)+'% trên đồ thị tính đến Step '+n.step+'.';
}else{
  ai.textContent='Đang đồng bộ dự đoán...';
  ai.style.color='#94a3b8';
  status.textContent=({Illicit:'BẤT THƯỜNG · NHÃN ELLIPTIC',Licit:'HỢP LỆ · NHÃN ELLIPTIC',Unknown:'CHƯA XÁC ĐỊNH · UNKNOWN'})[n.label]||'CHƯA XÁC ĐỊNH';
  status.style.color=color;
  status.style.borderColor=color;
  document.getElementById('note').textContent='Thông tin giao dịch #'+n.id+' tại Step '+n.step+'.';
}}
const chooser=document.getElementById('tx-select');[...data.nodes].sort((a,b)=>(a.center?-1:0)-(b.center?-1:0)||a.id-b.id).forEach(n=>{const o=document.createElement('option');o.value=String(n.id);const np=data.node_predictions&&data.node_predictions[String(n.id)];const pTxt=np?' · AI: '+(np.probability*100).toFixed(1)+'%':'';o.textContent=(n.center?'★ #':'#')+n.id+' · '+n.label+' · '+n.hop+'-hop'+pTxt;chooser.appendChild(o)});chooser.addEventListener('change',()=>show(txById.get(Number(chooser.value))));
canvas.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,moved:false,yaw,pitch};canvas.setPointerCapture(e.pointerId)});
canvas.addEventListener('pointermove',e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.abs(dx)+Math.abs(dy)>3)drag.moved=true;yaw=drag.yaw+dx*.006;pitch=Math.max(-1.35,Math.min(1.35,drag.pitch+dy*.006))});
canvas.addEventListener('pointerup',e=>{if(drag&&!drag.moved){const r=canvas.getBoundingClientRect(),n=pick(e.clientX-r.left,e.clientY-r.top);show(n)}drag=null});
canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.58,Math.min(2.5,zoom*(e.deltaY<0?1.09:.92)))},{passive:false});show(txById.get(data.center_tx));
</script></body></html>'''
    html = template.replace("__PAYLOAD__", payload)
    return html, len(selected), len(visible_edges), degree, truncated, total_discovered
