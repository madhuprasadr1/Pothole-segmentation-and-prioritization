import json
import ssl
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from app import build_server
from ssl_utils import ascii_qr, ensure_self_signed_cert, get_lan_ips, svg_qr, wrap_server_ssl


class _FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr)

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class _FakeSeg:
    def __init__(self):
        self.predictor = SimpleNamespace(trackers=[])

    def track(self, frame, **kwargs):
        class _Boxes:
            xyxy = _FakeTensor([[15, 25, 75, 85]])
            conf = _FakeTensor([0.88])
            id = _FakeTensor([1])

            def __len__(self):
                return 1

        masks = SimpleNamespace(xy=[np.array([[15, 25], [75, 25], [75, 85], [15, 85]], dtype=np.float32)])
        return [SimpleNamespace(boxes=_Boxes(), masks=masks)]


class MobileHttpsPhase3Tests(unittest.TestCase):
    def test_self_signed_san_cert_and_qr_helpers(self):
        with tempfile.TemporaryDirectory() as td:
            c1, k1 = ensure_self_signed_cert(cert_dir=td)
            self.assertTrue(c1.is_file() and k1.is_file())
            mtime1 = c1.stat().st_mtime_ns
            # Second call with same SANs reuses cached PEM files
            c2, _ = ensure_self_signed_cert(cert_dir=td)
            self.assertEqual(c2.stat().st_mtime_ns, mtime1)
            # Adding a new IP regenerates SAN cert cleanly
            c3, _ = ensure_self_signed_cert(cert_dir=td, extra_ips=["192.0.2.55"])
            self.assertTrue(c3.is_file())

        qr_txt = ascii_qr("https://192.168.1.50:8000/mobile")
        self.assertGreater(len(qr_txt.splitlines()), 10)
        qr_svg = svg_qr("https://192.168.1.50:8000/mobile")
        self.assertIn("<svg", qr_svg)
        self.assertIn("<rect", qr_svg)
        self.assertIsInstance(get_lan_ips(), list)

    def test_https_server_mobile_page_qr_and_tls_ingest(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cert_path, key_path = ensure_self_signed_cert(cert_dir=td / "certs")
            server, manager = build_server(
                "127.0.0.1", 0, _FakeSeg(), None, "cpu", False, "CPU Test",
                out_root=td / "jobs", https_enabled=True,
            )
            wrap_server_ssl(server, cert_path, key_path)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()

            client_ctx = ssl._create_unverified_context()
            try:
                base = f"https://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/mobile", context=client_ctx) as resp:
                    self.assertEqual(resp.status, 200)
                    html = resp.read().decode("utf-8")
                    self.assertIn("Mount the phone. Never handle it while riding.", html)
                    self.assertIn("watchPosition", html)
                    self.assertIn("wakeLock", html)
                    self.assertIn("facingMode", html)

                with urllib.request.urlopen(f"{base}/api/connect-info", context=client_ctx) as resp:
                    ci = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(ci["https_enabled"])
                    self.assertEqual(ci["scheme"], "https")
                    self.assertTrue(ci["primary_mobile_url"].startswith("https://"))

                with urllib.request.urlopen(f"{base}/api/qr.svg", context=client_ctx) as resp:
                    self.assertEqual(resp.headers.get("Content-Type"), "image/svg+xml; charset=utf-8")
                    self.assertIn("<svg", resp.read().decode("utf-8"))

                frame = np.zeros((160, 200, 3), dtype=np.uint8)
                _, buf = cv2.imencode(".jpg", frame)
                req = urllib.request.Request(
                    f"{base}/api/ingest/tls_phone?preset=close",
                    data=buf.tobytes(),
                    method="POST",
                    headers={"Content-Type": "image/jpeg", "X-Lat": "12.9716", "X-Lon": "77.5946", "X-Acc": "5.0"},
                )
                with urllib.request.urlopen(req, context=client_ctx) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("X-Proc-Ms", resp.headers)
                    res = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(res["frame_idx"], 1)
            finally:
                manager.shutdown()
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
