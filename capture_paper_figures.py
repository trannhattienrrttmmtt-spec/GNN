# -*- coding: utf-8 -*-
"""Capture IEEE-quality high-DPI screenshots of BlockGuard AI into ./paper_figures/.

Generates:
  - ./paper_figures/fig2_live_monitor.png  (Giám sát trực tiếp)
  - ./paper_figures/fig3_utxo_xai.png      (Phân tích giao dịch — Bitcoin Mainnet UTXO 2D + XAI)

Viewport: 1600x920 with device_scale_factor=2 (~300 DPI crisp rendering).
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time
import urllib.request
from typing import Optional

from PIL import Image
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "paper_figures"
APP_URL = "http://localhost:8501"
HEALTH_URL = f"{APP_URL}/_stcore/health"


def is_streamlit_ready(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def start_streamlit_background() -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ROOT / "app.py"),
        "--server.port",
        "8501",
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 60.0
    while time.time() < deadline:
        if is_streamlit_ready(timeout=2.0):
            return proc
        if proc.poll() is not None:
            raise RuntimeError(f"Streamlit exited prematurely with code {proc.returncode}")
        time.sleep(0.5)
    proc.terminate()
    raise TimeoutError("Timed out waiting for Streamlit on http://localhost:8501")


def wait_streamlit_idle(page: Page, timeout_ms: int = 45000) -> None:
    """Wait until Streamlit finishes running and no spinners remain."""
    page.wait_for_selector('[data-testid="stSidebar"]', timeout=timeout_ms)
    # Wait for running indicator & spinners to disappear
    deadline = time.time() + (timeout_ms / 1000.0)
    while time.time() < deadline:
        running = page.locator('[data-testid="stStatusWidget"]').count()
        spinners = page.locator('[data-testid="stSpinner"]').count()
        if running == 0 and spinners == 0:
            break
        time.sleep(0.3)
    time.sleep(1.0)


def capture_full_main_area(page: Page, out_path: Path, base_width: int = 1600, base_height: int = 920) -> None:
    """Expand viewport height to fit stMain cleanly without clipping, then capture stMain at 2x DPI."""
    page.set_viewport_size({"width": base_width, "height": base_height})
    time.sleep(0.6)
    scroll_h = page.evaluate(
        """() => {
            const main = document.querySelector('[data-testid="stMain"]');
            const block = document.querySelector('[data-testid="stMainBlockContainer"]');
            const h1 = main ? main.scrollHeight : 0;
            const h2 = block ? Math.ceil(block.getBoundingClientRect().height + 90) : 0;
            return Math.max(h1, h2, 920);
        }"""
    )
    target_h = min(max(int(scroll_h) + 24, base_height), 2400)
    page.set_viewport_size({"width": base_width, "height": target_h})
    # Trigger Plotly responsive relayout after height change
    page.evaluate("window.dispatchEvent(new Event('resize'));")
    time.sleep(1.4)

    main_el = page.locator('[data-testid="stMain"]')
    main_el.screenshot(path=str(out_path))


def verify_image(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing screenshot: {path}")
    size_bytes = path.stat().st_size
    with Image.open(path) as img:
        w, h = img.size
        rgb = img.convert("RGB")
        extrema = rgb.getextrema()
        # Ensure image is not uniform/blank (each channel should have variance)
        non_blank = any((hi - lo) > 15 for lo, hi in extrema)
    if size_bytes < 25_000 or not non_blank:
        raise RuntimeError(f"Screenshot appears blank or corrupt: {path} ({size_bytes} bytes, {w}x{h})")
    return {"path": str(path), "width_px": w, "height_px": h, "size_bytes": size_bytes, "non_blank": non_blank}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started_proc: Optional[subprocess.Popen] = None

    if is_streamlit_ready():
        print(f"[+] Streamlit already running at {APP_URL}")
    else:
        print(f"[*] Starting Streamlit background server at {APP_URL}...")
        started_proc = start_streamlit_background()
        print(f"[+] Streamlit ready (PID {started_proc.pid})")

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": 1600, "height": 920},
                device_scale_factor=2,
            )
            page = context.new_page()
            page.goto(APP_URL, wait_until="networkidle", timeout=60000)
            wait_streamlit_idle(page)

            # -----------------------------------------------------------------
            # FIGURE 2: Giám sát trực tiếp
            # -----------------------------------------------------------------
            print("[*] Navigating to 'Giám sát trực tiếp'...")
            page.locator('[data-testid="stSidebar"] label', has_text="Giám sát trực tiếp").first.click()
            page.locator(".bg-page-title", has_text="Giám sát trực tiếp").wait_for(timeout=30000)
            wait_streamlit_idle(page)
            # Wait for Plotly charts and dataframe table to finish rendering
            page.wait_for_selector(".js-plotly-plot .main-svg", timeout=30000)
            page.wait_for_selector('[data-testid="stDataFrame"]', timeout=30000)
            time.sleep(1.5)

            fig2_path = OUT_DIR / "fig2_live_monitor.png"
            capture_full_main_area(page, fig2_path)
            info2 = verify_image(fig2_path)
            print(f"[+] Saved {fig2_path.name}: {info2['width_px']}x{info2['height_px']} px ({info2['size_bytes']:,} bytes)")

            # -----------------------------------------------------------------
            # FIGURE 3: Cảnh báo -> Chọn giao dịch bất thường (>=P95/>=P99) -> UTXO 2D + XAI
            # -----------------------------------------------------------------
            print("[*] Navigating to 'Cảnh báo' to open a real anomaly TXID with XAI & 2D UTXO graph...")
            page.set_viewport_size({"width": 1600, "height": 920})
            page.locator('[data-testid="stSidebar"] label', has_text="Cảnh báo").first.click()
            page.locator(".bg-page-title", has_text="Cảnh báo bất thường").wait_for(timeout=30000)
            wait_streamlit_idle(page)

            # Click "Xem XAI cho giao dịch này" on the real anomaly alert from SQLite
            xai_btn = page.get_by_role("button", name="Xem XAI cho giao dịch này")
            xai_btn.wait_for(timeout=30000)
            xai_btn.click()

            # Wait for Phân tích giao dịch + XAI + 2D UTXO graph to finish computing & rendering
            page.locator(".bg-page-title", has_text="Phân tích giao dịch").wait_for(timeout=45000)
            page.locator(".bg-section-title", has_text="Giải thích XAI").wait_for(timeout=90000)
            wait_streamlit_idle(page, timeout_ms=90000)
            # Ensure all 3 Plotly figures (2D UTXO graph + Reconstruction + IG FixedRef) rendered
            deadline = time.time() + 30.0
            while time.time() < deadline:
                if page.locator(".js-plotly-plot .main-svg").count() >= 3:
                    break
                time.sleep(0.4)
            time.sleep(1.5)

            fig3_path = OUT_DIR / "fig3_utxo_xai.png"
            capture_full_main_area(page, fig3_path)
            info3 = verify_image(fig3_path)
            print(f"[+] Saved {fig3_path.name}: {info3['width_px']}x{info3['height_px']} px ({info3['size_bytes']:,} bytes)")

            browser.close()
    finally:
        if started_proc is not None:
            print(f"[*] Stopping temporary Streamlit process (PID {started_proc.pid})...")
            started_proc.terminate()
            try:
                started_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                started_proc.kill()
            print("[+] Cleanup complete.")


if __name__ == "__main__":
    main()
