# -*- coding: utf-8 -*-
"""BlockGuard AI — Minimal Dark Blockchain Intelligence Design System (`ui_theme.py`).

Design Tokens:
- Main background: #0B1220
- Sidebar: #0D1624
- Card background: #131E2E
- Border: #26364D
- Primary text: #E2E8F0
- Secondary text: #94A3B8
- Primary accent: #38BDF8
- Success: #22C55E
- Warning: #F59E0B
- Critical: #EF4444
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import plotly.graph_objects as go
import streamlit as st

try:
    from zoneinfo import ZoneInfo

    VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")
except Exception:
    VN_TZ = timezone(timedelta(hours=7))

COLORS = {
    "bg": "#0B1220",
    "sidebar": "#0D1624",
    "card": "#131E2E",
    "border": "#26364D",
    "text": "#E2E8F0",
    "muted": "#94A3B8",
    "accent": "#38BDF8",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "critical": "#EF4444",
}

# Canonical Vietnamese Localization Maps (DB remains strictly English/UTC)
SERVICE_STATE_VI: Dict[str, str] = {
    "STOPPED": "Đã dừng",
    "RUNNING": "Đang hoạt động",
    "PAUSED": "Tạm dừng",
    "STARTING": "Đang khởi động",
    "STOPPING": "Đang dừng",
    "ERROR": "Lỗi",
    "STALE": "Mất tín hiệu",
}

ALERT_LEVEL_VI: Dict[str, str] = {
    "Below threshold": "Dưới ngưỡng",
    "Elevated anomaly": "Bất thường",
    "High anomaly": "Bất thường cao",
    "Very high anomaly": "Bất thường rất cao",
}

ALERT_LEVEL_ORDER_RAW = [
    "Below threshold",
    "Elevated anomaly",
    "High anomaly",
    "Very high anomaly",
]

ALERT_LEVEL_ORDER_VI = [ALERT_LEVEL_VI[k] for k in ALERT_LEVEL_ORDER_RAW]

ALERT_LEVEL_COLOR_VI: Dict[str, str] = {
    "Dưới ngưỡng": "#22C55E",
    "Bất thường": "#38BDF8",
    "Bất thường cao": "#F59E0B",
    "Bất thường rất cao": "#EF4444",
}

REVIEW_STATUS_VI: Dict[str, str] = {
    "ALL": "Tất cả",
    "UNREVIEWED": "Chưa rà soát",
    "ACKNOWLEDGED": "Đã xác nhận",
    "DISMISSED": "Đã bỏ qua",
}

TX_STATUS_VI: Dict[str, str] = {
    "confirmed": "Đã xác nhận",
    "Confirmed": "Đã xác nhận",
    "unconfirmed": "Chờ xác nhận",
    "Unconfirmed": "Chờ xác nhận",
    "mempool": "Chờ xác nhận",
    "SCORED": "Đã phân tích",
    "PENDING": "Chờ phân tích",
    "SKIPPED": "Bỏ qua",
    "FAILED": "Lỗi",
}


def localize_service_state(state: Any) -> str:
    s = str(state or "").strip()
    return SERVICE_STATE_VI.get(s.upper(), s or "Không xác định")


def localize_alert_level(level: Any) -> str:
    s = str(level or "").strip()
    if s in ALERT_LEVEL_VI:
        return ALERT_LEVEL_VI[s]
    if s == "ALL":
        return "Tất cả"
    return s or "—"


def localize_review_status(status: Any) -> str:
    s = str(status or "").strip()
    return REVIEW_STATUS_VI.get(s.upper(), s or "—")


def localize_tx_status(status: Any) -> str:
    s = str(status or "").strip()
    return TX_STATUS_VI.get(s, TX_STATUS_VI.get(s.lower(), s or "—"))


def format_vn_time(value: Any, fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    """Convert UTC ISO timestamp or Unix epoch to Asia/Ho_Chi_Minh (UTC+7) display string."""
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        try:
            dt = datetime.fromtimestamp(float(value), tz=timezone.utc).astimezone(VN_TZ)
            return dt.strftime(fmt)
        except Exception:
            return str(value)
    s = str(value).strip()
    if not s or s.lower() in {"none", "nan", "nat"}:
        return "—"
    try:
        iso = s[:-1] + "+00:00" if s.endswith("Z") else s
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(VN_TZ).strftime(fmt)
    except Exception:
        return s[:19]


BLOCKGUARD_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  color-scheme: dark;
  --bg-main: #0B1220;
  --bg-sidebar: #0D1624;
  --bg-card: #131E2E;
  --border-subtle: #26364D;
  --text-primary: #E2E8F0;
  --text-secondary: #94A3B8;
  --accent-primary: #38BDF8;
  --status-success: #22C55E;
  --status-warning: #F59E0B;
  --status-critical: #EF4444;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  color: var(--text-primary);
}

[data-testid="stAppViewContainer"], [data-testid="stMain"], section.main, .stApp {
  background-color: var(--bg-main) !important;
  color: var(--text-primary) !important;
}

[data-testid="stHeader"] {
  background-color: rgba(11, 18, 32, 0.90) !important;
  backdrop-filter: blur(8px);
  border-bottom: 1px solid rgba(38, 54, 77, 0.45);
  height: 2.75rem !important;
  z-index: 999 !important;
}

/* Balanced top padding: always clears fixed stHeader (2.75rem) without excessive blank gap */
.main .block-container, [data-testid="stMainBlockContainer"] {
  max-width: 1440px;
  padding-top: 3.6rem !important;
  padding-bottom: 2.0rem !important;
  padding-left: 1.8rem !important;
  padding-right: 1.8rem !important;
}

/* Single Minimal Collapsible Sidebar Navigation (Clean Menu — No Radio Circles) */
section[data-testid="stSidebar"] {
  background-color: var(--bg-sidebar) !important;
  border-right: 1px solid var(--border-subtle);
}

section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding-top: 1.0rem !important;
}

section[data-testid="stSidebar"] [role="radiogroup"] {
  gap: 4px;
}

/* Hide native radio circle indicator ONLY inside sidebar navigation menu */
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
  display: none !important;
}

section[data-testid="stSidebar"] [role="radiogroup"] label {
  padding: 10px 14px;
  border-radius: 10px;
  border: 1px solid transparent;
  border-left: 3px solid transparent;
  background: transparent;
  color: var(--text-secondary) !important;
  font-size: 13.5px;
  font-weight: 500;
  white-space: nowrap;
  width: 100%;
  cursor: pointer;
  transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease;
}

section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
  background-color: rgba(56, 189, 248, 0.08);
  color: var(--text-primary) !important;
}

section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background-color: rgba(56, 189, 248, 0.14);
  border-color: rgba(56, 189, 248, 0.25);
  border-left: 3px solid #38BDF8;
  color: var(--text-primary) !important;
}

section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {
  color: #E2E8F0 !important;
  font-weight: 600 !important;
}

/* Typography */
.bg-page-title {
  font-size: 26px;
  font-weight: 700;
  color: #F8FAFC !important;
  letter-spacing: -0.02em;
  line-height: 1.25;
  position: relative;
  z-index: 1;
  margin: 0 0 4px 0;
  padding-top: 2px;
}

.bg-page-sub {
  font-size: 13px;
  color: #94A3B8;
  position: relative;
  z-index: 1;
  margin: 0 0 14px 0;
}

.bg-section-title {
  font-size: 15.5px;
  font-weight: 600;
  color: #E2E8F0;
  margin: 14px 0 8px 0;
}

/* Minimal Cards */
[data-testid="stVerticalBlockBorderWrapper"] {
  background-color: var(--bg-card) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: 12px !important;
  padding: 16px !important;
}

.bg-kpi {
  background-color: #131E2E;
  border: 1px solid #26364D;
  border-radius: 10px;
  padding: 13px 15px;
  height: 100%;
}

.bg-kpi-label {
  font-size: 12px;
  font-weight: 500;
  color: #94A3B8;
  margin-bottom: 5px;
}

.bg-kpi-value {
  font-size: 26px;
  font-weight: 700;
  color: #E2E8F0;
  line-height: 1.15;
  letter-spacing: -0.02em;
  font-variant-numeric: tabular-nums;
}

.bg-kpi-sub {
  font-size: 12px;
  color: #94A3B8;
  margin-top: 5px;
}

.bg-badge {
  display: inline-block;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
}

/* Inputs & Primary Buttons */
[data-testid="stTextInput"] input {
  background-color: #0B1220 !important;
  border: 1px solid #26364D !important;
  border-radius: 10px !important;
  color: #E2E8F0 !important;
  font-family: 'JetBrains Mono', monospace;
  font-size: 13px !important;
}

[data-baseweb="select"] > div {
  background-color: #0B1220 !important;
  border-color: #26364D !important;
  border-radius: 10px !important;
  color: #E2E8F0 !important;
}

[data-testid="stBaseButton-primary"] {
  background-color: #38BDF8 !important;
  color: #0B1220 !important;
  border: none !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
}

[data-testid="stBaseButton-secondary"] {
  background-color: #131E2E !important;
  color: #E2E8F0 !important;
  border: 1px solid #26364D !important;
  border-radius: 10px !important;
  font-weight: 500 !important;
}
</style>
"""


def inject_blockguard_theme() -> None:
    st.markdown(BLOCKGUARD_CSS, unsafe_allow_html=True)


def render_page_title(title: str, subtitle: str = "") -> None:
    sub_html = f'<div class="bg-page-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="bg-page-title">{title}</div>{sub_html}', unsafe_allow_html=True)


def render_section_title(title: str) -> None:
    st.markdown(f'<div class="bg-section-title">{title}</div>', unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, subtext: str = "", value_color: str = "#E2E8F0") -> None:
    st.markdown(
        f"""
        <div class="bg-kpi">
          <div class="bg-kpi-label">{label}</div>
          <div class="bg-kpi-value" style="color:{value_color}">{value}</div>
          <div class="bg-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_badge(text: str, tone: str = "accent") -> str:
    tone_map = {
        "success": ("rgba(34,197,94,0.16)", "#22C55E"),
        "warning": ("rgba(245,158,11,0.16)", "#F59E0B"),
        "critical": ("rgba(239,68,68,0.16)", "#EF4444"),
        "accent": ("rgba(56,189,248,0.16)", "#38BDF8"),
        "muted": ("rgba(148,163,184,0.16)", "#94A3B8"),
    }
    bg, fg = tone_map.get(tone, tone_map["accent"])
    return f'<span class="bg-badge" style="background:{bg};color:{fg};border:1px solid {fg}44">{text}</span>'


def style_minimal_plotly(fig: go.Figure, title: str = "", height: int = 320, x_title: str = "", y_title: str = "") -> go.Figure:
    """Apply consistent minimal dark styling with ZERO `undefined` Plotly title/axis artifacts."""
    layout_kw = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0D1624",
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        height=int(height),
        margin=dict(l=16, r=16, t=40 if title else 16, b=24),
        xaxis=dict(gridcolor="rgba(38,54,77,0.45)", zerolinecolor="rgba(38,54,77,0.7)", title_text=x_title or None),
        yaxis=dict(gridcolor="rgba(38,54,77,0.45)", zerolinecolor="rgba(38,54,77,0.7)", title_text=y_title or None),
    )
    if title:
        layout_kw["title"] = dict(text=str(title), font=dict(size=14, color="#E2E8F0"), x=0.01)
    else:
        layout_kw["title"] = None
    fig.update_layout(**layout_kw)
    return fig


def style_severity_dataframe(df: Any, col_name: str):
    """Apply consistent severity colors matching ALERT_LEVEL_COLOR_VI to a DataFrame column."""
    bg_map = {
        "Dưới ngưỡng": "rgba(34, 197, 94, 0.14)",
        "Bất thường": "rgba(56, 189, 248, 0.14)",
        "Bất thường cao": "rgba(245, 158, 11, 0.16)",
        "Bất thường rất cao": "rgba(239, 68, 68, 0.18)",
    }

    def _cell_css(val: Any) -> str:
        s = str(val)
        fg = ALERT_LEVEL_COLOR_VI.get(s)
        if not fg:
            return ""
        bg = bg_map.get(s, "transparent")
        return f"color: {fg}; background-color: {bg}; font-weight: 600;"

    styler = df.style
    if hasattr(styler, "map"):
        return styler.map(_cell_css, subset=[col_name])
    return styler.applymap(_cell_css, subset=[col_name])


def render_plotly(fig: go.Figure, *, display_mode_bar: bool = False) -> None:
    """Render Plotly chart using Streamlit 1.50+ config dict with ZERO deprecated keyword warnings."""
    st.plotly_chart(
        fig,
        config={"responsive": True, "displayModeBar": bool(display_mode_bar)},
    )
