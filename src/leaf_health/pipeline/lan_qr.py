"""LAN URL + QR code helpers for opening the local Streamlit UI on a phone over the same Wi-Fi.

Convenience only: no modelling, no I/O beyond a connectionless UDP socket used to ask the OS which
local interface would route outward (``connect`` on a UDP socket sends no packets). Depends on the
standard library plus the pure-Python ``segno`` package (imported lazily, only when a QR is rendered).
Deliberately imports nothing heavy (no torch / transformers / cv2 / streamlit).
"""

from __future__ import annotations

import ipaddress
import socket

LOOPBACK = "127.0.0.1"
# Probe targets: one public, then common LAN gateways / private ranges (no packets are sent).
_PROBE_TARGETS = ("8.8.8.8", "192.168.1.1", "10.255.255.255", "172.16.0.1")


def _probe(target: str) -> str | None:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.settimeout(0.2)
        s.connect((target, 80))
        ip = s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()
    return ip if _usable(ip) else None


def _usable(ip: str) -> bool:
    try:
        a = ipaddress.IPv4Address(ip)
    except ValueError:
        return False
    return not (a.is_loopback or a.is_unspecified or a.is_link_local or a.is_multicast)


def _is_lan(ip: str) -> bool:
    """RFC 1918 private address (typical home/office Wi-Fi); excludes CGNAT/VPN ranges like 100.64/10."""
    a = ipaddress.IPv4Address(ip)
    return any(a in ipaddress.IPv4Network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))


def get_lan_ip() -> str:
    """Best-guess IPv4 address of this machine on the local network; ``127.0.0.1`` if offline / no LAN.

    Candidates come from UDP route probes and the hostname's addresses. An RFC 1918 private address
    (what a phone on the same Wi-Fi can reach) is preferred over others (e.g. a VPN tunnel address).
    """
    cands: list[str] = []
    for t in _PROBE_TARGETS:
        ip = _probe(t)
        if ip and ip not in cands:
            cands.append(ip)
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            if _usable(ip) and ip not in cands:
                cands.append(ip)
    except OSError:
        pass
    for ip in cands:
        if _is_lan(ip):
            return ip
    return cands[0] if cands else LOOPBACK


def build_lan_url(port: int = 8501, ip: str | None = None, scheme: str = "http") -> str:
    """``http://<lan-ip>:<port>`` (the IP is auto-detected when not given)."""
    if not (isinstance(port, int) and 0 < port < 65536):
        raise ValueError(f"invalid port: {port!r}")
    if scheme not in ("http", "https"):
        raise ValueError(f"invalid scheme: {scheme!r}")
    return f"{scheme}://{ip or get_lan_ip()}:{port}"


def _qr(url: str):
    if not url:
        raise ValueError("url must be a non-empty string")
    import segno  # lazy: pure Python, only needed when a QR is actually drawn
    return segno.make(url, error="m", micro=False)


def render_terminal_qr(url: str, border: int = 4, ansi: bool = True) -> str:
    """QR code as Unicode half-block text (two module rows per text line).

    ``border`` is the quiet zone in modules; the QR spec (and Google Lens) needs 4. Dark modules are drawn
    with block glyphs. With ``ansi=True`` (default) every line is wrapped in
    black-on-bright-white ANSI colours, so the code scans the same on light and dark terminal themes.
    """
    rows = [[bool(m) for m in row] for row in _qr(url).matrix_iter(scale=1, border=border)]
    if len(rows) % 2:
        rows.append([False] * len(rows[0]))
    glyph = {(True, True): "█", (True, False): "▀", (False, True): "▄", (False, False): " "}
    lines = ["".join(glyph[(a, b)] for a, b in zip(top, bot)) for top, bot in zip(rows[0::2], rows[1::2])]
    if ansi:
        lines = [f"\x1b[30;107m{ln}\x1b[0m" for ln in lines]
    return "\n".join(lines)


def render_qr_png_bytes(url: str, scale: int = 8, border: int = 4) -> bytes:
    """QR code as PNG bytes (segno writes PNG with the stdlib only), e.g. for ``st.image``."""
    import io
    buf = io.BytesIO()
    _qr(url).save(buf, kind="png", scale=scale, border=border, dark="#000000", light="#ffffff")
    return buf.getvalue()
