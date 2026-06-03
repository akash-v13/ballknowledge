"""start.py — One-click local launcher for BallAnalytics.

Starts the FastAPI server on http://127.0.0.1:8000 and opens the whiteboard
in the default browser. Stop the app with Ctrl-C in this console window.

Run:
    py -3.14 start.py
    # or just double-click start.bat
"""

import socket
import threading
import time
import webbrowser

import uvicorn

HOST = "127.0.0.1"
PORT = 8000
URL  = f"http://{HOST}:{PORT}/"


def _wait_for_port(host: str, port: int, timeout: float = 15.0) -> bool:
    """Poll the TCP port until the server accepts connections, or timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.4)
            try:
                s.connect((host, port))
                return True
            except (ConnectionRefusedError, socket.timeout, OSError):
                time.sleep(0.25)
    return False


def _open_browser_when_ready() -> None:
    if _wait_for_port(HOST, PORT):
        webbrowser.open(URL)
    else:
        print(f"\n[start.py] server didn't come up in time — open {URL} manually.\n")


if __name__ == "__main__":
    print(f"BallAnalytics — starting on {URL}")
    print("press Ctrl-C in this window to stop.\n")
    threading.Thread(target=_open_browser_when_ready, daemon=True).start()
    # log_level="info" so the user sees request logs in the console.
    uvicorn.run("api.main:app", host=HOST, port=PORT, log_level="info")
