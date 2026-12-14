# -*- coding: utf-8 -*-
"""BlockGuard AI — Minimal Dark Blockchain Intelligence Dashboard (`app.py`).

7-page product architecture with strict lazy loading and single-source-of-truth navigation:
1. Tổng quan
2. Phân tích giao dịch (Bitcoin Mainnet default + Elliptic Research)
3. Giám sát trực tiếp (with @st.fragment partial refresh)
4. Cảnh báo
5. Mạng lưới giao dịch
6. Nghiên cứu mô hình (5 lazy sections including isolated Legacy experiments)
7. Cài đặt
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web.ui_theme import inject_blockguard_theme

NAV_ITEMS = [
    ("◫  Tổng quan", "Tổng quan"),
    ("⌕  Phân tích giao dịch", "Phân tích giao dịch"),
    ("◉  Giám sát trực tiếp", "Giám sát trực tiếp"),
    ("△  Cảnh báo", "Cảnh báo"),
    ("☍  Mạng lưới giao dịch", "Mạng lưới giao dịch"),
    ("▤  Nghiên cứu mô hình", "Nghiên cứu mô hình"),
    ("⚙  Cài đặt", "Cài đặt"),
]
LABEL_TO_PAGE = dict(NAV_ITEMS)
PAGE_TO_LABEL = {v: k for k, v in NAV_ITEMS}
DEFAULT_PAGE = "Tổng quan"

st.set_page_config(
    page_title="BlockGuard AI | Blockchain Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_blockguard_theme()


def _sync_navigation_before_widgets() -> None:
    """Single source of truth for navigation state, resolved BEFORE sidebar widget instantiation."""
    pending = st.session_state.pop("bg_pending_nav", None) or st.session_state.pop("bg_nav_target", None)
    if pending and pending in PAGE_TO_LABEL:
        st.session_state["bg_active_page"] = pending
        st.session_state["blockguard_nav_radio"] = PAGE_TO_LABEL[pending]
        return

    if "blockguard_nav_radio" not in st.session_state:
        active = st.session_state.get("bg_active_page", DEFAULT_PAGE)
        if active not in PAGE_TO_LABEL:
            active = DEFAULT_PAGE
        st.session_state["bg_active_page"] = active
        st.session_state["blockguard_nav_radio"] = PAGE_TO_LABEL[active]


def _on_sidebar_nav_change() -> None:
    lbl = st.session_state.get("blockguard_nav_radio")
    if lbl in LABEL_TO_PAGE:
        st.session_state["bg_active_page"] = LABEL_TO_PAGE[lbl]


def _render_sidebar() -> str:
    _sync_navigation_before_widgets()

    with st.sidebar:
        st.markdown(
            """
            <div style="padding:4px 4px 16px 4px;border-bottom:1px solid #26364D;margin-bottom:14px;">
              <div style="font-size:17px;font-weight:700;color:#E2E8F0;letter-spacing:-0.01em;">
                <span style="color:#38BDF8">◈</span> BlockGuard AI
              </div>
              <div style="font-size:11px;color:#94A3B8;margin-top:2px;">
                Blockchain Intelligence Platform
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        selected_label = st.radio(
            "Điều hướng",
            [lbl for lbl, _ in NAV_ITEMS],
            label_visibility="collapsed",
            key="blockguard_nav_radio",
            on_change=_on_sidebar_nav_change,
        )
        page = LABEL_TO_PAGE[selected_label]
        st.session_state["bg_active_page"] = page

        st.markdown(
            """
            <div style="margin-top:24px;padding:12px;border-radius:10px;background:#131E2E;border:1px solid #26364D;font-size:12px;color:#94A3B8;line-height:1.55;">
              <div style="color:#E2E8F0;font-weight:600;margin-bottom:4px;">Hai nhánh độc lập</div>
              <div>• <span style="color:#38BDF8">Bitcoin Mainnet</span>: Anomaly Detection</div>
              <div>• <span style="color:#E2E8F0">Elliptic</span>: Supervised Classification</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return page


def _dispatch_active_page(active_page: str) -> None:
    """Lazy-import and execute ONLY the currently active page."""
    if active_page == "Tổng quan":
        from web.ui_pages_core import render_overview_page
        render_overview_page()
    elif active_page == "Phân tích giao dịch":
        from web.ui_pages_core import render_transaction_analysis_page
        render_transaction_analysis_page()
    elif active_page == "Giám sát trực tiếp":
        from web.ui_pages_core import render_live_monitoring_page
        render_live_monitoring_page()
    elif active_page == "Cảnh báo":
        from web.ui_pages_core import render_alerts_page
        render_alerts_page()
    elif active_page == "Mạng lưới giao dịch":
        from web.ui_pages_research import render_network_page
        render_network_page()
    elif active_page == "Nghiên cứu mô hình":
        from web.ui_pages_research import render_model_research_page
        render_model_research_page()
    else:
        from web.ui_pages_research import render_settings_page
        render_settings_page()


active_page = _render_sidebar()
_dispatch_active_page(active_page)
