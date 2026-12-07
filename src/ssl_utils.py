"""Self-signed LAN HTTPS certificate generation, LAN IP discovery, and QR helpers."""
from __future__ import annotations

import datetime
import ipaddress
import socket
import ssl
import subprocess
from pathlib import Path

from utils import ROOT

DEFAULT_CERTS_DIR = ROOT / "data" / "certs"


def get_lan_ips() -> list[str]:
    """Return non-loopback local IPv4 addresses sorted consistently (best primary first)."""
    found: list[str] = []

    # 1. Preferred outbound interface IP (does not send network packets)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith(("127.", "169.254.")):
                found.append(ip)
    except OSError:
        pass

    # 2. All local interface addresses returned by hostname lookup
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith(("127.", "169.254.")) and ip not in found:
                found.append(ip)
    except OSError:
        pass

    return found


def _parse_existing_cert_sans(cert_path: Path) -> set[str]:
    """Extract SAN entries (IP/DNS strings) from an existing PEM certificate."""
    try:
        from cryptography import x509

        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        now = datetime.datetime.now(datetime.timezone.utc)
        not_after = (
            cert.not_valid_after_utc
            if hasattr(cert, "not_valid_after_utc")
            else cert.not_valid_after.replace(tzinfo=datetime.timezone.utc)
        )
        if not_after < now + datetime.timedelta(days=1):
            return set()
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        out = {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}
        out |= {str(dns) for dns in san.get_values_for_type(x509.DNSName)}
        return out
    except Exception:  # noqa: BLE001
        return set()


def _generate_with_cryptography(cert_path: Path, key_path: Path, san_ips: list[str], san_dns: list[str]) -> None:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = datetime.datetime.now(datetime.timezone.utc)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Pothole Detection Local Studio"),
        x509.NameAttribute(NameOID.COMMON_NAME, san_ips[0] if san_ips else "localhost"),
    ])

    alt_names: list[x509.GeneralName] = [x509.DNSName(d) for d in san_dns]
    for ip_str in san_ips:
        alt_names.append(x509.IPAddress(ipaddress.ip_address(ip_str)))

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(alt_names), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )

    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


def _generate_with_openssl(cert_path: Path, key_path: Path, san_ips: list[str], san_dns: list[str], cnf_path: Path) -> None:
    san_lines = [f"DNS.{i} = {d}" for i, d in enumerate(san_dns, 1)]
    san_lines += [f"IP.{i} = {ip}" for i, ip in enumerate(san_ips, 1)]
    cnf_path.write_text(
        "[req]\ndistinguished_name = dn\nx509_extensions = v3_req\nprompt = no\n"
        "[dn]\nCN = localhost\n[v3_req]\nsubjectAltName = @alt_names\n[alt_names]\n" + "\n".join(san_lines) + "\n",
        encoding="utf-8",
    )
    candidates = ["openssl", r"C:\Program Files\Git\usr\bin\openssl.exe"]
    exe = next((c for c in candidates if Path(c).is_file() or c == "openssl"), "openssl")
    subprocess.run(
        [
            exe, "req", "-x509", "-newkey", "rsa:2048", "-nodes",
            "-keyout", str(key_path), "-out", str(cert_path),
            "-days", "365", "-config", str(cnf_path),
        ],
        check=True,
        capture_output=True,
    )


def ensure_self_signed_cert(
    cert_dir: Path | str | None = None,
    extra_ips: list[str] | None = None,
    extra_dns: list[str] | None = None,
) -> tuple[Path, Path]:
    """Ensure a valid self-signed SAN TLS cert exists covering localhost + LAN IPv4 addresses."""
    out_dir = Path(cert_dir) if cert_dir else DEFAULT_CERTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cert_path = out_dir / "cert.pem"
    key_path = out_dir / "key.pem"

    lan = get_lan_ips()
    san_ips = list(dict.fromkeys(["127.0.0.1", *lan, *(extra_ips or [])]))
    san_dns = list(dict.fromkeys(["localhost", socket.gethostname(), *(extra_dns or [])]))
    needed = set(san_ips) | set(san_dns)

    if cert_path.is_file() and key_path.is_file():
        existing = _parse_existing_cert_sans(cert_path)
        if needed.issubset(existing):
            return cert_path, key_path

    try:
        _generate_with_cryptography(cert_path, key_path, san_ips, san_dns)
    except ImportError:
        _generate_with_openssl(cert_path, key_path, san_ips, san_dns, out_dir / "openssl_san.cnf")
    return cert_path, key_path


def wrap_server_ssl(httpd, cert_path: Path | str, key_path: Path | str):
    """Wrap a HTTPServer socket in TLS server mode."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    return httpd


def ascii_qr(data: str) -> str:
    """Render a compact Unicode half-block QR code suitable for terminals."""
    import qrcode

    qr = qrcode.QRCode(border=1, box_size=1)
    qr.add_data(data)
    qr.make(fit=True)
    m = qr.get_matrix()
    lines = []
    # Pair two rows vertically with upper/lower half-block chars to stay compact & square
    for r in range(0, len(m), 2):
        row1 = m[r]
        row2 = m[r + 1] if r + 1 < len(m) else [False] * len(row1)
        chars = []
        for top, bot in zip(row1, row2):
            # Dark modules shown as black space or white depending on terminal; invert cleanly with light quiet border
            if not top and not bot:
                chars.append("█")
            elif not top and bot:
                chars.append("▀")
            elif top and not bot:
                chars.append("▄")
            else:
                chars.append(" ")
        lines.append("".join(chars))
    return "\n".join(lines)


def svg_qr(data: str) -> str:
    """Generate a crisp standalone SVG QR code string without external image deps."""
    import qrcode

    qr = qrcode.QRCode(border=2, box_size=1)
    qr.add_data(data)
    qr.make(fit=True)
    m = qr.get_matrix()
    n = len(m)
    rects = []
    for y, row in enumerate(m):
        for x, dark in enumerate(row):
            if dark:
                rects.append(f'<rect x="{x}" y="{y}" width="1" height="1" fill="#0f172a"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {n} {n}" shape-rendering="crispEdges">'
        f'<rect width="{n}" height="{n}" fill="#ffffff"/>'
        + "".join(rects)
        + "</svg>"
    )
