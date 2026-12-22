"""start.py — One-click local launcher for BallAnalytics.

Starts the FastAPI server and opens the whiteboard in the default browser.
Stop the app with Ctrl-C in this window.

Run:
    uv run start.py                 # uses port 8000, or the next free one
    uv run start.py --port 9000     # insist on a port
"""

import argparse
import socket
import threading
import time
import webbrowser

import uvicorn

HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def _in_use(port: int) -> bool:
    """True when something already answers on the port.

    Connecting is more reliable than binding here: another app listening on all
    interfaces can leave 127.0.0.1 bindable, and we would end up opening the
    browser on that app instead of ours.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex((HOST, port)) == 0


def pick_port(preferred: int, tries: int = 20) -> int:
    for port in range(preferred, preferred + tries):
        if not _in_use(port):
            return port
    raise SystemExit(f"No free port between {preferred} and {preferred + tries - 1}.")


def _open_browser_when_ready(port: int, timeout: float = 15.0) -> None:
    url = f"http://{HOST}:{port}/"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _in_use(port):
            webbrowser.open(url)
            return
        time.sleep(0.25)
    print(f"\n[start.py] server didn't come up in time — open {url} manually.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the whiteboard locally")
    parser.add_argument("--port", type=int, help="use exactly this port")
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    args = parser.parse_args()

    if args.port and _in_use(args.port):
        raise SystemExit(f"Port {args.port} is already in use by another program.")
    port = args.port or pick_port(DEFAULT_PORT)

    print(f"BallAnalytics — starting on http://{HOST}:{port}/")
    print("press Ctrl-C in this window to stop.\n")
    if not args.no_browser:
        threading.Thread(target=_open_browser_when_ready, args=(port,), daemon=True).start()
    uvicorn.run("api.main:app", host=HOST, port=port, log_level="info")


if __name__ == "__main__":
    main()
