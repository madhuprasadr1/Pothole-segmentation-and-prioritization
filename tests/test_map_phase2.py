import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from app import build_server
from geo_db import TrackReport
from map_layers import build_deck_spec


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
        return [SimpleNamespace(boxes=None, masks=None)]


class MapPhase2Tests(unittest.TestCase):
    def test_pydeck_layers_and_mapbox_env_toggle(self):
        with tempfile.TemporaryDirectory() as td:
            server, manager = build_server("127.0.0.1", 0, _FakeSeg(), None, "cpu", False, "CPU Test", out_root=Path(td) / "jobs")
            try:
                repo = manager.geo_repo
                now = time.time()
                repo.record_vehicle_point("s1", 12.9715, 77.5945, acc_m=4.0, heading_deg=90.0, speed_mps=6.0, ts=now - 1.0)
                repo.record_vehicle_point("s1", 12.9716, 77.5948, acc_m=4.0, heading_deg=90.0, speed_mps=6.0, ts=now)
                repo.upsert_track_report(TrackReport(
                    report_id="s1:1", session_id="s1", track_id=1, lat=12.97165, lon=77.5949,
                    acc_m=3.5, heading_deg=90.0, severity_votes={"high": 4}, max_area_ratio=0.06,
                    mean_conf=0.92, frames_seen=5, exposure=1.0, observed_at=now, geo_quality="good",
                ))
                repo.upsert_track_report(TrackReport(
                    report_id="s1:2", session_id="s1", track_id=2, lat=12.9720, lon=77.5952,
                    acc_m=4.0, heading_deg=90.0, severity_votes={"low": 4}, max_area_ratio=0.01,
                    mean_conf=0.75, frames_seen=4, exposure=0.5, observed_at=now - 60.0, geo_quality="good",
                ))

                spec_dark = build_deck_spec(repo, theme="dark", density="heatmap", now_ts=now)
                types = [l["@@type"] for l in spec_dark["deck"]["layers"]]
                self.assertIn("ColumnLayer", types)
                self.assertIn("ScatterplotLayer", types)
                self.assertIn("HeatmapLayer", types)
                self.assertIn("PathLayer", types)
                self.assertIn("IconLayer", types)
                self.assertIn("TextLayer", types)
                self.assertEqual(spec_dark["deck"]["mapProvider"], "carto")
                self.assertEqual(spec_dark["deck"]["initialViewState"]["pitch"], 55.0)
                self.assertFalse(spec_dark["has_mapbox"])

                # Hexagon toggle + light theme
                spec_hex = build_deck_spec(repo, theme="light", density="hexagon", now_ts=now)
                self.assertIn("HexagonLayer", [l["@@type"] for l in spec_hex["deck"]["layers"]])
                self.assertIn("positron", spec_hex["deck"]["mapStyle"])

                # Band filter excludes P1
                spec_p3 = build_deck_spec(repo, bands={"P3"}, now_ts=now)
                self.assertEqual(spec_p3["filtered_count"], 1)
                self.assertEqual(spec_p3["potholes"][0]["band"], "P3")

                # Empty bands set returns 0 potholes
                spec_none = build_deck_spec(repo, bands=set(), now_ts=now)
                self.assertEqual(spec_none["filtered_count"], 0)

                # Optional MAPBOX_API_KEY switches satellite style
                old_key = os.environ.get("MAPBOX_API_KEY")
                os.environ["MAPBOX_API_KEY"] = "pk.test_dummy_key"
                try:
                    spec_sat = build_deck_spec(repo, theme="satellite", now_ts=now)
                    self.assertTrue(spec_sat["has_mapbox"])
                    self.assertEqual(spec_sat["deck"]["mapProvider"], "mapbox")
                    self.assertIn("satellite", spec_sat["deck"]["mapStyle"])
                finally:
                    if old_key is None:
                        os.environ.pop("MAPBOX_API_KEY", None)
                    else:
                        os.environ["MAPBOX_API_KEY"] = old_key
            finally:
                manager.shutdown()
                server.server_close()

    def test_map_endpoints_offline_bundle_and_204_revision(self):
        with tempfile.TemporaryDirectory() as td:
            server, manager = build_server("127.0.0.1", 0, _FakeSeg(), None, "cpu", False, "CPU Test", out_root=Path(td) / "jobs")
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                # 1. Standalone /map page + vendored offline pydeck JS bundle
                with urllib.request.urlopen(f"{base}/map") as resp:
                    self.assertEqual(resp.status, 200)
                    html = resp.read().decode("utf-8")
                    self.assertIn("/static/vendor/deck-bundle.js", html)

                with urllib.request.urlopen(f"{base}/static/vendor/deck-bundle.js") as resp:
                    self.assertEqual(resp.status, 200)
                    bundle = resp.read(4096)
                    self.assertIn(b"webpackUniversalModuleDefinition", bundle)

                # 2. Initial /api/map/state?rev=-1 -> 200 + rev
                with urllib.request.urlopen(f"{base}/api/map/state?rev=-1") as resp:
                    self.assertEqual(resp.status, 200)
                    d1 = json.loads(resp.read().decode("utf-8"))
                rev1 = d1["rev"]

                # 3. Poll with current rev -> strict 204 No Content
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", f"/api/map/state?rev={rev1}")
                r204 = conn.getresponse()
                r204.read()
                self.assertEqual(r204.status, 204)

                # 4. Insert a pothole -> rev increments -> old rev returns 200 with new pothole
                manager.geo_repo.upsert_track_report(TrackReport(
                    report_id="s1:9", session_id="s1", track_id=9, lat=12.9718, lon=77.5947,
                    acc_m=3.0, heading_deg=45.0, severity_votes={"high": 3}, max_area_ratio=0.05,
                    mean_conf=0.90, frames_seen=4, exposure=0.8, observed_at=time.time(), geo_quality="good",
                ))
                conn.request("GET", f"/api/map/state?rev={rev1}")
                r200 = conn.getresponse()
                body = r200.read().decode("utf-8")
                conn.close()
                self.assertEqual(r200.status, 200)
                d2 = json.loads(body)
                self.assertGreater(d2["rev"], rev1)
                self.assertEqual(d2["stats"]["total"], 1)
            finally:
                manager.shutdown()
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
