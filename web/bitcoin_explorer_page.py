from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from bitcoin_api_client import (
    BitcoinAPIClient,
    BitcoinAPIError,
    InvalidTxidError,
    MAX_ALLOWED_DEPTH,
    MAX_ALLOWED_NODES,
    RateLimitExceededError,
    TransactionNotFoundError,
    UpstreamAPIError,
    get_default_client,
    validate_txid,
)
from bitcoin_feature_extractor import extract_observable_features
from bitcoin_graph_builder import build_utxo_graph, build_utxo_plotly_figure
from bitcoin_transaction_parser import (
    format_btc_display,
    format_sats_display,
    parse_transaction,
)


VERIFIABLE_MAINNET_SAMPLES: List[Dict[str, str]] = [
    {
        "label": "₿ Block #170 · Giao dịch P2P đầu tiên",
        "txid": "f4184fc596403b9d638783cf57adfe4c75c605f6356fbc91338530e9831e9e16",
        "desc": "Giao dịch chuyển Bitcoin đầu tiên trong lịch sử trên Mainnet (Block #170, năm 2009).",
    },
    {
        "label": "🍕 Block #57043 · Bitcoin Pizza (10.000 BTC)",
        "txid": "cca7507897abc89628f450e8b1e0c6fca4ec3f7b34cccf55f3f531c659ff4d79",
        "desc": "Giao dịch nhiều đầu vào (131 UTXO inputs) nổi tiếng năm 2010 — kiểm thử giới hạn node tự động.",
    },
    {
        "label": "⛏️ Block #170 · Giao dịch Coinbase",
        "txid": "b1fea52486ce0c62bb442b530a3f0132b826c74e473d1f2c220bfa78111c5082",
        "desc": "Giao dịch Coinbase phát hành khối mới (không có prevout đầu vào).",
    },
]

AI_STATUS_REQUIRED_MESSAGE = (
    "Chế độ dữ liệu blockchain thực tế hiện chỉ hỗ trợ thu thập và phân tích giao dịch. "
    "Mô hình Elliptic-GNN chưa được xác minh trên dữ liệu đầu vào này nên chưa cung cấp dự đoán Illicit/Licit."
)


def _execute_live_bundle_lookup(
    clean_txid: str,
    max_depth: int,
    max_nodes: int,
    max_api_requests: int,
    client: Optional[BitcoinAPIClient] = None,
) -> Dict[str, Any]:
    active_client = client if client is not None else get_default_client()
    related = active_client.get_related_transactions(
        clean_txid,
        max_depth=max_depth,
        max_nodes=max_nodes,
        max_api_requests=max_api_requests,
    )
    center_raw = related["transactions"][clean_txid]
    center_outspends = related["outspends"].get(clean_txid)
    parsed_center = parse_transaction(center_raw, raw_outspends=center_outspends)

    graph = build_utxo_graph(
        center_txid=clean_txid,
        raw_transactions=related["transactions"],
        outspends_by_txid=related["outspends"],
        max_nodes=max_nodes,
        upstream_incomplete=bool(related["is_incomplete"]),
        upstream_reasons=list(related["truncation_reasons"]),
    )
    observable = extract_observable_features(parsed_center, graph=graph)
    return {
        "txid": clean_txid,
        "parsed_tx": parsed_center,
        "observable": observable,
        "graph": graph,
        "provider_used": related["provider_used"],
        "providers_used": related["providers_used"],
        "api_requests_made": related["api_requests_made"],
        "max_depth": related["max_depth"],
        "max_nodes": related["max_nodes"],
    }


@st.cache_data(ttl=45, max_entries=256, show_spinner=False)
def _cached_quick_confirmation_check(clean_txid: str) -> bool:
    status = get_default_client().get_transaction_status(clean_txid)
    return bool(status.get("confirmed", False))


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def _cached_confirmed_mainnet_bundle(
    clean_txid: str, max_depth: int, max_nodes: int, max_api_requests: int
) -> Dict[str, Any]:
    return _execute_live_bundle_lookup(clean_txid, max_depth, max_nodes, max_api_requests)


@st.cache_data(ttl=45, max_entries=64, show_spinner=False)
def _cached_unconfirmed_mainnet_bundle(
    clean_txid: str, max_depth: int, max_nodes: int, max_api_requests: int
) -> Dict[str, Any]:
    return _execute_live_bundle_lookup(clean_txid, max_depth, max_nodes, max_api_requests)


def fetch_mainnet_analysis_bundle(
    txid_input: str,
    max_depth: int = 1,
    max_nodes: int = 20,
    max_api_requests: int = 35,
) -> Dict[str, Any]:
    """Validate TXID and load live Bitcoin Mainnet bundle with confirmation-aware TTL caching."""
    clean_txid = validate_txid(txid_input)
    bounded_depth = max(1, min(int(max_depth), MAX_ALLOWED_DEPTH))
    bounded_nodes = max(1, min(int(max_nodes), MAX_ALLOWED_NODES))
    bounded_reqs = max(4, min(int(max_api_requests), 45))

    is_confirmed = _cached_quick_confirmation_check(clean_txid)
    if is_confirmed:
        return _cached_confirmed_mainnet_bundle(clean_txid, bounded_depth, bounded_nodes, bounded_reqs)
    return _cached_unconfirmed_mainnet_bundle(clean_txid, bounded_depth, bounded_nodes, bounded_reqs)


def _short_hash(txid: Optional[str]) -> str:
    if not txid:
        return "—"
    return "{}…{}".format(txid[:10], txid[-10:])


def _render_inputs_table(parsed_tx: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for inp in parsed_tx["input_references"]:
        if inp["is_coinbase"]:
            addr_text = "Coinbase (Phát hành khối mới — không có địa chỉ nguồn)"
            val_btc_text = "Phát hành khối mới"
            val_sats_text = "—"
            prev_ref = "Coinbase (Không có giao dịch trước)"
            vout_idx_text = "—"
        else:
            addr_text = (
                inp["address"]
                if inp["address"] is not None
                else "Không có địa chỉ tiêu chuẩn (Script: {})".format(inp.get("script_type") or "chưa rõ")
            )
            val_btc_text = (
                "{:,.8f}".format(inp["value_btc"])
                if inp["value_btc"] is not None
                else "Thiếu prevout"
            )
            val_sats_text = (
                "{:,}".format(inp["value_sats"])
                if inp["value_sats"] is not None
                else "Thiếu prevout"
            )
            prev_ref = inp["prev_txid"] or "Không xác định"
            vout_idx_text = str(inp["prev_vout_index"]) if inp["prev_vout_index"] is not None else "—"

        rows.append(
            {
                "Input #": inp["input_index"],
                "Địa chỉ nguồn (nếu API cung cấp)": addr_text,
                "Giá trị (BTC)": val_btc_text,
                "Giá trị (sats)": val_sats_text,
                "Giao dịch trước (Previous TXID)": prev_ref,
                "Output Index (vout)": vout_idx_text,
                "SegWit Witness": "Có" if inp["has_witness"] else "Không",
            }
        )
    return pd.DataFrame(rows)


def _render_outputs_table(parsed_tx: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for out in parsed_tx["output_references"]:
        if out["is_op_return"]:
            addr_text = "OP_RETURN (Dữ liệu nhúng — không phải địa chỉ nhận)"
        elif out["address"] is not None:
            addr_text = out["address"]
        else:
            addr_text = "Không có địa chỉ tiêu chuẩn (Script: {})".format(out.get("script_type") or "nonstandard")

        if out["is_spent"] is True:
            spend_status = "Đã chi tiêu (Spent)"
        elif out["is_spent"] is False:
            spend_status = "Chưa chi tiêu (Unspent UTXO)"
        else:
            spend_status = "Chưa xác định (Thiếu outspends)"

        rows.append(
            {
                "Output # (vout)": out["output_index"],
                "Địa chỉ đích (nếu API cung cấp)": addr_text,
                "Giá trị (BTC)": "{:,.8f}".format(out["value_btc"]) if out["value_btc"] is not None else "—",
                "Giá trị (sats)": "{:,}".format(out["value_sats"]) if out["value_sats"] is not None else "—",
                "Trạng thái chi tiêu": spend_status,
                "Giao dịch tiêu thụ (Spending TXID)": out["spending_txid"] or "—",
                "Loại Script": out["script_type"] or "—",
            }
        )
    return pd.DataFrame(rows)


def render_live_bitcoin_explorer(page_header_fn, panel_heading_fn, kpi_card_fn) -> None:
    """Render the Phase 1 Live Bitcoin Mainnet Transaction Explorer page."""
    page_header_fn(
        "Phân Tích Giao Dịch Bitcoin Thực Tế (Bitcoin Mainnet Explorer)",
        "Truy vấn dữ liệu on-chain trực tiếp từ mạng Bitcoin Mainnet qua Mempool.space / Blockstream API — tách biệt hoàn toàn với bộ dữ liệu nghiên cứu Elliptic.",
        "CHẾ ĐỘ BITCOIN MAINNET THỰC TẾ · PHASE 1",
        show_loaded_status=False,
    )

    # Mode separation notice (Section 9)
    st.markdown(
        '<div style="padding:13px 18px;margin-bottom:16px;border-radius:16px;'
        'border:1px solid rgba(56,189,248,0.38);background:linear-gradient(135deg,rgba(12,25,44,0.92),rgba(13,15,24,0.96));'
        'color:#E2E8F0;font-size:0.84rem;line-height:1.55;">'
        '<strong style="color:#38BDF8">🌐 TÁCH BIỆT CHẾ ĐỘ VẬN HÀNH:</strong> '
        'Bạn đang ở <b>Bitcoin Mainnet Explorer</b> (nhập mã băm <b>TXID 64 ký tự hex</b> thật trên chuỗi khối Bitcoin). '
        'Chế độ này hoạt động độc lập, <b>không trộn lẫn</b> với mã số nguyên nội bộ của <b>Elliptic Research Dataset (203.769 giao dịch)</b> '
        'và không đưa dữ liệu Mainnet vào mô hình RF/GAT cũ.'
        '</div>',
        unsafe_allow_html=True,
    )

    # =========================================================================
    # SECTION A — TRANSACTION LOOKUP
    # =========================================================================
    with st.container(border=True):
        panel_heading_fn(
            "SECTION A — Tra cứu Giao dịch Bitcoin Mainnet (Transaction Lookup)",
            "Nhập mã băm TXID 64 ký tự thập lục phân (0-9, a-f) hoặc chọn nhanh một giao dịch lịch sử có thể kiểm chứng bên dưới",
            "🔎",
        )
        sample_cols = st.columns(len(VERIFIABLE_MAINNET_SAMPLES), gap="small")
        clicked_sample_txid: Optional[str] = None
        for idx, sample in enumerate(VERIFIABLE_MAINNET_SAMPLES):
            with sample_cols[idx]:
                if st.button(
                    sample["label"],
                    key="live_btc_sample_btn_{}".format(idx),
                    help=sample["desc"],
                    use_container_width=True,
                ):
                    clicked_sample_txid = sample["txid"]

        if clicked_sample_txid is not None:
            st.session_state["live_btc_txid_input"] = clicked_sample_txid
            st.session_state["live_btc_active_query"] = {
                "txid": clicked_sample_txid,
                "max_depth": int(st.session_state.get("live_btc_depth_ctrl", 1)),
                "max_nodes": int(st.session_state.get("live_btc_nodes_ctrl", 20)),
            }

        default_txid = st.session_state.get(
            "live_btc_txid_input",
            VERIFIABLE_MAINNET_SAMPLES[0]["txid"],
        )
        with st.form("live_bitcoin_lookup_form", clear_on_submit=False):
            c_tx, c_depth, c_nodes = st.columns([2.2, 0.75, 0.95], vertical_alignment="bottom")
            with c_tx:
                txid_raw = st.text_input(
                    "Bitcoin Transaction Hash (TXID · 64 ký tự hex)",
                    value=default_txid,
                    key="live_btc_txid_input",
                    placeholder="Ví dụ: f4184fc596403b9d638783cf57adfe4c75c605f6356fbc91338530e9831e9e16",
                )
            with c_depth:
                max_depth = st.selectbox(
                    "Độ sâu đồ thị UTXO",
                    options=[1, 2],
                    index=0,
                    format_func=lambda d: "{} bước ({}-hop)".format(d, d),
                    key="live_btc_depth_ctrl",
                )
            with c_nodes:
                max_nodes = st.slider(
                    "Giới hạn số nút tối đa",
                    min_value=5,
                    max_value=30,
                    value=20,
                    step=5,
                    key="live_btc_nodes_ctrl",
                )
            submitted = st.form_submit_button("Tra cứu giao dịch", type="primary", width="stretch")

        st.caption(
            "Nguồn dữ liệu HTTPS cố định trong allowlist: `mempool.space/api` (chính) và `blockstream.info/api` (dự phòng tự động). "
            "Giới hạn bảo vệ: tối đa 2 hop, 30 nút và 35 truy vấn API mỗi lần tra cứu."
        )

    if submitted:
        st.session_state["live_btc_active_query"] = {
            "txid": txid_raw,
            "max_depth": int(max_depth),
            "max_nodes": int(max_nodes),
        }

    active_query = st.session_state.get("live_btc_active_query")
    if not active_query:
        st.info("Nhập một Bitcoin TXID hợp lệ (64 ký tự hex) và bấm **Tra cứu giao dịch** để tải dữ liệu thực tế trên chuỗi.")
        return

    # Validate & Fetch with clear error states
    try:
        clean_txid = validate_txid(active_query["txid"])
    except InvalidTxidError as exc:
        st.error("❌ Lỗi định dạng TXID: {}".format(exc))
        return

    with st.spinner("Đang kết nối mạng Bitcoin Mainnet và tải dữ liệu giao dịch UTXO…"):
        try:
            bundle = fetch_mainnet_analysis_bundle(
                clean_txid,
                max_depth=int(active_query["max_depth"]),
                max_nodes=int(active_query["max_nodes"]),
                max_api_requests=35,
            )
        except TransactionNotFoundError as exc:
            st.warning("🔍 Không tìm thấy TXID trên Bitcoin Mainnet: {}".format(exc))
            return
        except RateLimitExceededError as exc:
            st.error("⏳ Tạm thời chạm giới hạn tốc độ gọi API (Rate Limit): {}".format(exc))
            return
        except UpstreamAPIError as exc:
            st.error("🌐 Lỗi kết nối nhà cung cấp Blockchain API: {}".format(exc))
            return
        except BitcoinAPIError as exc:
            st.error("⚠️ Lỗi xử lý dữ liệu Bitcoin API: {}".format(exc))
            return

    parsed_tx = bundle["parsed_tx"]
    observable = bundle["observable"]
    graph = bundle["graph"]
    features = observable["features"]

    # =========================================================================
    # SECTION F (Also surfaced prominently + dedicated section below) & SECTION B
    # =========================================================================
    st.write("")
    with st.container(border=True):
        panel_heading_fn(
            "SECTION B — Tổng quan Giao dịch (Transaction Overview)",
            "Nguồn phản hồi API: {} · Đã chuẩn hóa theo số nguyên satoshis (1 BTC = 100.000.000 sats)".format(
                bundle["provider_used"]
            ),
            "📋",
        )
        st.markdown(
            '<div style="padding:10px 14px;margin-bottom:14px;border-radius:12px;'
            'background:rgba(9,10,16,0.88);border:1px solid rgba(245,158,11,0.32);'
            'font-family:\'JetBrains Mono\',monospace;font-size:0.84rem;color:#FDE68A;word-break:break-all;">'
            '<span style="color:#94A3B8;font-family:\'Plus Jakarta Sans\',sans-serif;font-weight:700;">Transaction Hash (TXID): </span>'
            '{}</div>'.format(parsed_tx["txid"]),
            unsafe_allow_html=True,
        )

        conf_tone = "#22C55E" if parsed_tx["is_confirmed"] else "#A855F7"
        conf_label = "Đã xác nhận (Confirmed)" if parsed_tx["is_confirmed"] else "Chưa xác nhận (Mempool)"
        height_str = (
            "Block #{:,}".format(parsed_tx["block_height"])
            if parsed_tx["block_height"] is not None
            else "Chưa có khối (Unconfirmed)"
        )
        date_str = parsed_tx["block_time_utc"] or "Chưa có thời gian khối"
        fee_str = (
            "{} ({})".format(format_btc_display(parsed_tx["fee_sats"]), format_sats_display(parsed_tx["fee_sats"]))
            if parsed_tx["fee_sats"] is not None
            else "Không xác định"
        )
        fee_rate = features.get("fee_rate_sat_vb")
        fee_detail = "{:.2f} sat/vB".format(fee_rate) if fee_rate is not None else ("Coinbase" if parsed_tx["is_coinbase"] else "")
        size_str = (
            "{:,} bytes".format(parsed_tx["transaction_size"])
            if parsed_tx["transaction_size"] is not None
            else "N/A"
        )
        vsize_detail = (
            "vSize: {:,} vB · Weight: {:,} WU".format(parsed_tx["vsize"], parsed_tx["transaction_weight"])
            if parsed_tx["vsize"] is not None and parsed_tx["transaction_weight"] is not None
            else ""
        )

        k_cols = st.columns(6, gap="small")
        with k_cols[0]:
            kpi_card_fn("⛓️", "Trạng thái xác nhận", conf_label, conf_tone, height_str)
        with k_cols[1]:
            kpi_card_fn("🕒", "Thời gian xác nhận", date_str, "#38BDF8")
        with k_cols[2]:
            in_badge = "Coinbase" if parsed_tx["is_coinbase"] else "UTXO Inputs"
            kpi_card_fn("📥", "Số lượng Input", str(parsed_tx["input_count"]), "#F59E0B", in_badge)
        with k_cols[3]:
            kpi_card_fn("📤", "Số lượng Output", str(parsed_tx["output_count"]), "#F59E0B", "UTXO Outputs")
        with k_cols[4]:
            kpi_card_fn("⚡", "Phí giao dịch (Fee)", format_sats_display(parsed_tx["fee_sats"]), "#A855F7", fee_detail)
        with k_cols[5]:
            kpi_card_fn("📦", "Kích thước (Size)", size_str, "#38BDF8", vsize_detail)

        st.write("")
        meta_left, meta_right = st.columns(2, gap="medium")
        with meta_left:
            st.markdown(
                '<div class="metadata-line"><span>Tổng giá trị Đầu vào (Total Inputs)</span><strong>{}</strong></div>'.format(
                    "{} ({})".format(
                        format_btc_display(parsed_tx["total_input_sats"]),
                        format_sats_display(parsed_tx["total_input_sats"]),
                    )
                    if parsed_tx["total_input_sats"] is not None
                    else ("Không áp dụng (Giao dịch Coinbase)" if parsed_tx["is_coinbase"] else "Thiếu dữ liệu prevout đầy đủ")
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="metadata-line"><span>Tổng giá trị Đầu ra (Total Outputs)</span><strong>{} ({})</strong></div>'.format(
                    format_btc_display(parsed_tx["total_output_sats"]),
                    format_sats_display(parsed_tx["total_output_sats"]),
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="metadata-line"><span>Phí giao dịch (BTC / Satoshis)</span><strong>{}</strong></div>'.format(fee_str),
                unsafe_allow_html=True,
            )
        with meta_right:
            st.markdown(
                '<div class="metadata-line"><span>Phiên bản (Version) &amp; Locktime</span><strong>v{} · Locktime {}</strong></div>'.format(
                    parsed_tx["transaction_version"] if parsed_tx["transaction_version"] is not None else "N/A",
                    parsed_tx["locktime"] if parsed_tx["locktime"] is not None else "N/A",
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="metadata-line"><span>Giao dịch Coinbase</span><strong>{}</strong></div>'.format(
                    "Có (Phát hành khối mới)" if parsed_tx["is_coinbase"] else "Không (Chuyển UTXO thông thường)"
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="metadata-line"><span>Nhà cung cấp dữ liệu On-Chain</span><strong>{}</strong></div>'.format(
                    ", ".join(bundle["providers_used"]) if bundle["providers_used"] else bundle["provider_used"]
                ),
                unsafe_allow_html=True,
            )
        st.caption("Lưu ý kế toán UTXO: {}".format(parsed_tx["accounting_disclaimer"]))

    # =========================================================================
    # SECTION C — INPUT/OUTPUT DETAILS
    # =========================================================================
    st.write("")
    with st.container(border=True):
        panel_heading_fn(
            "SECTION C — Chi tiết Đầu vào & Đầu ra UTXO (Input / Output Details)",
            "Hiển thị chính xác dữ liệu từ blockchain; các đầu ra không có địa chỉ tiêu chuẩn (như P2PK cổ điển hoặc OP_RETURN) được ghi nhận trung thực, không giả định là địa chỉ đã biết",
            "⇄",
        )
        in_tab, out_tab = st.columns(2, gap="medium")
        with in_tab:
            st.markdown("**📥 Danh sách Inputs ({:,} đầu vào)**".format(parsed_tx["input_count"]))
            st.dataframe(_render_inputs_table(parsed_tx), hide_index=True, use_container_width=True)
        with out_tab:
            st.markdown("**📤 Danh sách Outputs ({:,} đầu ra)**".format(parsed_tx["output_count"]))
            st.dataframe(_render_outputs_table(parsed_tx), hide_index=True, use_container_width=True)

    # =========================================================================
    # SECTION D — BITCOIN NETWORK GRAPH
    # =========================================================================
    st.write("")
    with st.container(border=True):
        panel_heading_fn(
            "SECTION D — Đồ thị Liên kết Giao dịch UTXO (Bitcoin Network Graph)",
            "Mỗi nút là một TXID thực tế; mũi tên có hướng (A → B) chỉ xuất hiện khi có bằng chứng trực tiếp giao dịch B tiêu thụ UTXO của giao dịch A",
            "🕸️",
        )
        if graph.graph.get("is_incomplete"):
            st.info(
                "ℹ️ **Lưu ý về phạm vi đồ thị lấy mẫu:** {} (Lý do giới hạn: `{}`). "
                "Hệ thống không tự suy diễn liên kết qua việc trùng địa chỉ.".format(
                    graph.graph.get("incomplete_notice", "Đồ thị chưa đầy đủ do giới hạn dữ liệu/API."),
                    ", ".join(graph.graph.get("incomplete_reasons", [])) or "bounded_sample",
                )
            )
        else:
            st.caption(
                "Đồ thị hiển thị {} nút giao dịch và {} liên kết chi tiêu UTXO có chứng cứ trực tiếp (giới hạn tối đa {} nút).".format(
                    graph.number_of_nodes(),
                    graph.number_of_edges(),
                    graph.graph.get("max_nodes", 20),
                )
            )

        fig = build_utxo_plotly_figure(graph, parsed_tx["txid"])
        st.plotly_chart(fig, config={"responsive": True, "displayModeBar": False})
        st.caption(
            "Di chuột lên từng nút để xem TXID đầy đủ, trạng thái khối và số lượng vào/ra; "
            "di chuột vào điểm giữa cạnh để xem chỉ số outpoint (`vout #`), giá trị BTC/sats và loại bằng chứng (`vin_prevout` / `outspend`)."
        )

    # =========================================================================
    # SECTION E — OBSERVABLE FEATURES
    # =========================================================================
    st.write("")
    with st.container(border=True):
        panel_heading_fn(
            "SECTION E — Đặc trưng Chuỗi khối Quan sát được (Observable Blockchain Features)",
            "Trích xuất trực tiếp từ giao dịch thật · Các trường không đủ dữ liệu được giữ nguyên trạng thái Missing (None), tuyệt đối không điền 0 giả tạo",
            "🧬",
        )
        feat_rows = []
        for feat_key, feat_val in features.items():
            is_missing = feat_val is None
            if is_missing:
                val_str = "Missing (None)"
            elif isinstance(feat_val, bool):
                val_str = "True" if feat_val else "False"
            elif isinstance(feat_val, int):
                val_str = "{:,}".format(feat_val)
            elif isinstance(feat_val, float):
                val_str = "{:,.4f}".format(feat_val)
            else:
                val_str = str(feat_val)

            feat_rows.append(
                {
                    "Tên đặc trưng (Observable Feature)": feat_key,
                    "Giá trị quan sát": val_str,
                    "Trạng thái dữ liệu": "⚠️ Thiếu dữ liệu (Missing)" if is_missing else "✅ Đã xác thực",
                    "Ý nghĩa kỹ thuật": observable["descriptions"].get(feat_key, ""),
                }
            )
        st.dataframe(pd.DataFrame(feat_rows), hide_index=True, use_container_width=True)

        dist = observable["feature_distinction"]
        d1, d2 = st.columns(2, gap="medium")
        with d1:
            st.markdown(
                '<div style="padding:12px 15px;border-radius:13px;border:1px solid rgba(34,197,94,0.35);background:rgba(12,28,24,0.75);font-size:0.82rem;line-height:1.55;">'
                '<strong style="color:#4ADE80">✅ Observable Blockchain Features (Đang hiển thị):</strong><br>{}</div>'.format(
                    dist["observable_blockchain_features"]
                ),
                unsafe_allow_html=True,
            )
        with d2:
            st.markdown(
                '<div style="padding:12px 15px;border-radius:13px;border:1px solid rgba(245,158,11,0.35);background:rgba(30,22,14,0.75);font-size:0.82rem;line-height:1.55;">'
                '<strong style="color:#FBBF24">🔒 Elliptic Proprietary Features (Không tương thích trực tiếp):</strong><br>{}</div>'.format(
                    dist["elliptic_proprietary_features"]
                ),
                unsafe_allow_html=True,
            )

    # =========================================================================
    # SECTION F — AI STATUS
    # =========================================================================
    st.write("")
    with st.container(border=True):
        panel_heading_fn(
            "SECTION F — Trạng thái Mô hình AI (AI Prediction Status)",
            "Nguyên tắc trung thực khoa học — Không áp dụng mô hình chưa xác minh lên dữ liệu Mainnet thô",
            "🛡️",
        )
        st.info(AI_STATUS_REQUIRED_MESSAGE)
