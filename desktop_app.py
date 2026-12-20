"""Native Windows Desktop App launcher for VeriCheck.

Starts the Flask ML verification backend on an available localhost port inside a
background thread, then opens VeriCheck in a native standalone desktop window
using pywebview (Windows WebView2). Falls back to Microsoft Edge / Chrome app mode
if WebView2 is unavailable.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from werkzeug.serving import make_server

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app import app as flask_app

ICON_PATH = BASE_DIR / "static" / "icons" / "vericheck.ico"


def _find_free_port(preferred: int = 5000) -> int:
    """Use preferred port if free, otherwise pick an ephemeral localhost port."""
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    return 0


def _wait_for_server(url: str, timeout: float = 12.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/api/health", timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def _launch_browser_app_mode(url: str) -> bool:
    """Fallback: launch Chromium/Edge in frameless standalone --app window mode."""
    candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for exe in candidates:
        if exe and os.path.exists(exe):
            proc = subprocess.Popen([exe, f"--app={url}", "--window-size=1220,840"])
            proc.wait()
            return True
    return False


def main() -> None:
    port = _find_free_port(preferred=5000)
    url = f"http://127.0.0.1:{port}"

    server = make_server("127.0.0.1", port, flask_app, threaded=True)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    _wait_for_server(url)

    try:
        try:
            import webview  # type: ignore

            window_kwargs = dict(
                title="VeriCheck — Social Media News Verification",
                url=url,
                width=1220,
                height=840,
                min_size=(390, 640),
                text_select=True,
                background_color="#f5f7fa",
            )
            window = webview.create_window(**window_kwargs)
            start_kwargs = {}
            if ICON_PATH.exists():
                start_kwargs["icon"] = str(ICON_PATH)
            webview.start(**start_kwargs)
        except Exception:
            if not _launch_browser_app_mode(url):
                import webbrowser
                webbrowser.open(url)
                # Keep server alive until user hits Ctrl+C
                while True:
                    time.sleep(1)
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
