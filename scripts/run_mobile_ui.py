"""Launch the Streamlit UI so a phone on the same Wi-Fi can open it (prints the LAN URL + a QR code).

    .venv/bin/python scripts/run_mobile_ui.py                  # offline (HF_HUB_OFFLINE=1), port 8501
    .venv/bin/python scripts/run_mobile_ui.py --port 8502 --online
    .venv/bin/python scripts/run_mobile_ui.py --dry-run        # print URL, QR and command; start nothing

Optional HTTPS (needed for the in-page live camera widget on a phone; see MOBILE_UI_REPORT.md):
    .venv/bin/python scripts/run_mobile_ui.py --ssl-cert certs/cert.pem --ssl-key certs/key.pem

Serves the existing app unchanged: same frozen models, gate thresholds and locked test splits.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from leaf_health.pipeline.lan_qr import (  # noqa: E402
    LOOPBACK, build_lan_url, get_lan_ip, render_qr_png_bytes, render_terminal_qr)

APP = ROOT / "app" / "streamlit_app.py"


def streamlit_bin() -> str:
    venv = ROOT / ".venv" / "bin" / "streamlit"
    if venv.exists():
        return str(venv)
    sibling = Path(sys.executable).with_name("streamlit")
    return str(sibling) if sibling.exists() else "streamlit"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Serve the Leaf Health UI on the local network and print a QR code.")
    p.add_argument("--port", type=int, default=8501, help="server port (default 8501)")
    p.add_argument("--host", default="0.0.0.0", help="bind address (default 0.0.0.0 = all interfaces)")
    p.add_argument("--ip", default=None, help="LAN IP to advertise in the URL/QR (default: auto-detect)")
    p.add_argument("--online", action="store_true",
                   help="allow Hugging Face Hub network access (default: offline, HF_HUB_OFFLINE=1)")
    p.add_argument("--ssl-cert", default=None, help="PEM certificate file to serve over HTTPS (with --ssl-key)")
    p.add_argument("--ssl-key", default=None, help="PEM private-key file to serve over HTTPS (with --ssl-cert)")
    p.add_argument("--no-qr", action="store_true", help="do not print the terminal QR code")
    p.add_argument("--no-qr-window", action="store_true",
                   help="do not open the QR as a PNG image in Preview (macOS; most reliable to scan)")
    p.add_argument("--dry-run", action="store_true", help="print the URL, QR and command, then exit")
    a = p.parse_args(argv)
    if not 0 < a.port < 65536:
        p.error(f"invalid --port {a.port}")
    if bool(a.ssl_cert) != bool(a.ssl_key):
        p.error("--ssl-cert and --ssl-key must be given together")
    for f in (a.ssl_cert, a.ssl_key):
        if f and not Path(f).is_file():
            p.error(f"file not found: {f}")
    return a


def build_command(a: argparse.Namespace) -> list[str]:
    cmd = [streamlit_bin(), "run", str(APP), "--server.address", a.host, "--server.port", str(a.port),
           "--server.headless", "true", "--browser.gatherUsageStats", "false"]
    if a.ssl_cert:
        cmd += ["--server.sslCertFile", a.ssl_cert, "--server.sslKeyFile", a.ssl_key]
    return cmd


def build_env(a: argparse.Namespace) -> dict[str, str]:
    env = dict(os.environ)
    if a.online:
        env.pop("HF_HUB_OFFLINE", None)
    else:
        env["HF_HUB_OFFLINE"] = "1"
    return env


def banner(a: argparse.Namespace, url: str) -> str:
    local_only = a.host in ("127.0.0.1", "localhost")
    lines = ["", "🍃 Leaf Health Analysis — phone access over local Wi-Fi", "",
             f"  Phone / LAN URL : {url}",
             f"  On this Mac     : {'https' if a.ssl_cert else 'http'}://localhost:{a.port}",
             f"  HF offline mode : {'off (--online)' if a.online else 'on (HF_HUB_OFFLINE=1)'}", ""]
    if not a.no_qr:
        lines += ["  Scan with your phone camera:", "", render_terminal_qr(url), ""]
    lines += ["  • The Mac and the phone must be on the SAME Wi-Fi network (guest/isolated Wi-Fi often blocks this).",
              "  • If macOS asks whether Python may accept incoming connections, click Allow",
              "    (System Settings → Network → Firewall → Options).",
              "  • QR not recognised? Use the QR image window, enlarge it, or type the URL above into the phone browser.",
              "  • Phone camera: use 'Upload photo' → your browser offers 'Take Photo'. The in-page live camera",
              "    only works over HTTPS or on localhost (see MOBILE_UI_REPORT.md)."]
    if local_only:
        lines.append(f"  ⚠ --host {a.host} accepts connections from this Mac only; the phone URL will not work.")
    if url.split("//", 1)[1].startswith(LOOPBACK):
        lines.append("  ⚠ No LAN address detected (offline?). Connect to Wi-Fi or pass --ip <address>.")
    lines += ["  Press Ctrl+C to stop the server.", ""]
    return "\n".join(lines)


def open_qr_window(url: str, folder: str) -> Path | None:
    """Write the QR as a PNG and open it in Preview (macOS). Pixel-exact, unlike terminal text."""
    png = Path(folder) / "leaf_health_phone_qr.png"
    png.write_bytes(render_qr_png_bytes(url, scale=12, border=4))
    if sys.platform == "darwin":
        subprocess.run(["open", str(png)], check=False)
        return png
    print(f"  QR image saved to {png}", flush=True)
    return png


def main(argv=None) -> int:
    a = parse_args(argv)
    url = build_lan_url(a.port, a.ip or get_lan_ip(), scheme="https" if a.ssl_cert else "http")
    print(banner(a, url), flush=True)
    cmd = build_command(a)
    if a.dry_run:
        print("Dry run — would execute:\n  " + " ".join(cmd))
        return 0
    with tempfile.TemporaryDirectory(prefix="leaf_qr_") as td:
        if not a.no_qr_window and open_qr_window(url, td):
            print("  Opened the QR code as an image (Preview) — scan that if the Terminal one is not recognised.\n",
                  flush=True)
        return serve(cmd, a)


def serve(cmd: list[str], a: argparse.Namespace) -> int:
    proc = subprocess.Popen(cmd, cwd=ROOT, env=build_env(a))
    try:
        return proc.wait()
    except KeyboardInterrupt:      # Ctrl+C reaches the whole foreground process group; let Streamlit exit
        try:
            return proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.send_signal(signal.SIGTERM)
            try:
                return proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                return proc.wait()
    finally:
        print("\nServer stopped.", flush=True)


if __name__ == "__main__":
    sys.exit(main())
