import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from app import build_server
from geo_db import GeoRepository, TrackReport
from geo_ref import GpsFilter, estimate_ground_distance_m, haversine_m, offset_lat_lon


class _FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr)

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class _FakeSeg:
    def __init__(self, delay_s: float = 0.0):
        self.delay_s = delay_s
        self.predictor = SimpleNamespace(trackers=[])

    def track(self, frame, **kwargs):
        if self.delay_s > 0:
            time.sleep(self.delay_s)

        class _Boxes:
            xyxy = _FakeTensor([[30, 60, 110, 110]])
            conf = _FakeTensor([0.91])
            id = _FakeTensor([7])

            def __len__(self):
                return 1

        masks = SimpleNamespace(xy=[np.array([[30, 60], [110, 60], [110, 110], [30, 110]], dtype=np.float32)])
        return [SimpleNamespace(boxes=_Boxes(), masks=masks)]


class _FakeCls:
    def predict(self, crop, **kwargs):
        return [SimpleNamespace(names={0: "high", 1: "low", 2: "medium"}, probs=SimpleNamespace(top1=0))]


class GeoRefTests(unittest.TestCase):
    def test_pinhole_distance_and_clamping(self):
        # At vertical image center with 12 deg downward pitch and 1.2 m height: d = 1.2 / tan(12 deg) ~= 5.65 m
        d_mid, ang_mid = estimate_ground_distance_m(y_bottom_px=240, frame_h=480, frame_w=640, camera_height_m=1.2, camera_pitch_deg=12.0, hfov_deg=70.0)
        self.assertAlmostEqual(ang_mid, 12.0, places=2)
        self.assertAlmostEqual(d_mid, 1.2 / 0.21255656, delta=0.1)

        # Very near bottom edge clamps to 2.0 m; near sky clamps to 25.0 m
        d_near, _ = estimate_ground_distance_m(y_bottom_px=479, frame_h=480, frame_w=640)
        d_far, _ = estimate_ground_distance_m(y_bottom_px=20, frame_h=480, frame_w=640)
        self.assertEqual(d_near, 2.0)
        self.assertEqual(d_far, 25.0)

    def test_offset_lat_lon_north_and_east(self):
        la0, lo0 = 12.9716, 77.5946
        la_n, lo_n = offset_lat_lon(la0, lo0, 15.0, 0.0)
        self.assertGreater(la_n, la0)
        self.assertAlmostEqual(lo_n, lo0, places=6)
        self.assertAlmostEqual(haversine_m(la0, lo0, la_n, lo_n), 15.0, delta=0.05)

        la_e, lo_e = offset_lat_lon(la0, lo0, 12.0, 90.0)
        self.assertAlmostEqual(la_e, la0, places=5)
        self.assertGreater(lo_e, lo0)
        self.assertAlmostEqual(haversine_m(la0, lo0, la_e, lo_e), 12.0, delta=0.05)

    def test_gps_filter_accuracy_gate_heading_and_low_quality(self):
        gf = GpsFilter()
        # Reject acc > 30 m
        self.assertIsNone(gf.update(12.97, 77.59, acc_m=42.0, heading_deg=90.0, ts=100.0))
        self.assertEqual(gf.rejected_poor_accuracy, 1)

        # Stationary fix without heading -> geo_quality='low', uses vehicle position directly
        fx1 = gf.update(12.9700, 77.5900, acc_m=5.0, heading_deg=None, speed_mps=0.0, ts=100.0)
        self.assertIsNotNone(fx1)
        self.assertIsNone(fx1.heading_deg)
        self.assertEqual(fx1.geo_quality, "low")
        proj_low = gf.project_detection(320, 640, 480)
        self.assertEqual(proj_low[4], "low")
        self.assertEqual(proj_low[6], 0.0)

        # Moving northward 10 m in 2 s (> 1 m/s) -> derives heading ~= 0 deg and good quality
        la2, lo2 = offset_lat_lon(12.9700, 77.5900, 10.0, 0.0)
        fx2 = gf.update(la2, lo2, acc_m=5.0, heading_deg=None, speed_mps=None, ts=102.0)
        self.assertIsNotNone(fx2.heading_deg)
        self.assertLess(abs(fx2.heading_deg), 2.0)
        self.assertEqual(fx2.geo_quality, "good")


class GeoDbTests(unittest.TestCase):
    def test_merge_5m_vs_distinct_20m_accuracy_widening_and_idempotency(self):
        with tempfile.TemporaryDirectory() as td:
            repo = GeoRepository(db_path=Path(td) / "test.sqlite")
            try:
                crop = np.full((120, 160, 3), 90, dtype=np.uint8)
                la0, lo0 = 12.971600, 77.594600

                # 1. Create first pothole at la0, lo0 (acc=3m, medium)
                r1 = repo.upsert_track_report(TrackReport(
                    report_id="s1:1",
                    session_id="s1",
                    track_id=1,
                    lat=la0,
                    lon=lo0,
                    acc_m=3.0,
                    heading_deg=0.0,
                    severity_votes={"low": 0, "medium": 2, "high": 0},
                    max_area_ratio=0.03,
                    mean_conf=0.80,
                    frames_seen=4,
                    exposure=0.8,
                    observed_at=1000.0,
                    geo_quality="good",
                    crop_bgr=crop,
                ))
                self.assertFalse(r1["merged"])
                pid1 = r1["pothole_id"]

                # Idempotent retry of s1:1 must NOT double count
                r1_dup = repo.upsert_track_report(TrackReport(
                    report_id="s1:1",
                    session_id="s1",
                    track_id=1,
                    lat=la0,
                    lon=lo0,
                    acc_m=3.0,
                    heading_deg=0.0,
                    severity_votes={"low": 0, "medium": 2, "high": 0},
                    max_area_ratio=0.03,
                    mean_conf=0.80,
                    frames_seen=4,
                    exposure=0.8,
                    observed_at=1000.0,
                    geo_quality="good",
                ))
                self.assertTrue(r1_dup["duplicate"])
                self.assertEqual(r1_dup["obs_count"], 1)

                # 2. Report within 3.5 m (<5 m) from session s2 (acc=15m, high severity x5) -> MERGES
                la_near, lo_near = offset_lat_lon(la0, lo0, 3.5, 90.0)
                r2 = repo.upsert_track_report(TrackReport(
                    report_id="s2:4",
                    session_id="s2",
                    track_id=4,
                    lat=la_near,
                    lon=lo_near,
                    acc_m=15.0,
                    heading_deg=90.0,
                    severity_votes={"low": 0, "medium": 0, "high": 5},
                    max_area_ratio=0.08,
                    mean_conf=0.92,
                    frames_seen=6,
                    exposure=0.8,
                    observed_at=1010.0,
                    geo_quality="medium",
                    crop_bgr=crop,
                ))
                self.assertTrue(r2["merged"])
                self.assertEqual(r2["pothole_id"], pid1)
                self.assertEqual(r2["obs_count"], 2)

                # Check accuracy-weighted mean stayed much closer to high-accuracy s1 than noisy s2
                rows = repo.list_potholes()
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["severity"], "high")
                self.assertEqual(rows[0]["dedup_merges"], 1)
                self.assertLess(haversine_m(la0, lo0, rows[0]["lat"], rows[0]["lon"]), 0.4)
                self.assertIsNotNone(repo.get_crop_bytes(pid1))
                self.assertLess(len(repo.get_crop_bytes(pid1)), 15_000)

                # 3. Report 20 m North -> DOES NOT MERGE
                la_far, lo_far = offset_lat_lon(la0, lo0, 20.0, 0.0)
                r3 = repo.upsert_track_report(TrackReport(
                    report_id="s3:1",
                    session_id="s3",
                    track_id=1,
                    lat=la_far,
                    lon=lo_far,
                    acc_m=4.0,
                    heading_deg=0.0,
                    severity_votes={"low": 3, "medium": 0, "high": 0},
                    max_area_ratio=0.01,
                    mean_conf=0.70,
                    frames_seen=3,
                    exposure=0.8,
                    observed_at=1020.0,
                    geo_quality="good",
                ))
                self.assertFalse(r3["merged"])
                self.assertEqual(len(repo.list_potholes()), 2)

                # 4. Auto-widened merge radius when BOTH fixes have poor accuracy (>12 m)
                la_p, lo_p = offset_lat_lon(la0, lo0, 200.0, 180.0)
                p_poor1 = repo.upsert_track_report(TrackReport(
                    report_id="s4:1", session_id="s4", track_id=1, lat=la_p, lon=lo_p, acc_m=22.0,
                    heading_deg=0.0, severity_votes={"medium": 2}, max_area_ratio=0.04,
                    mean_conf=0.8, frames_seen=3, exposure=0.8, observed_at=1030.0, geo_quality="medium",
                ))
                la_p2, lo_p2 = offset_lat_lon(la_p, lo_p, 8.5, 90.0)
                p_poor2 = repo.upsert_track_report(TrackReport(
                    report_id="s5:1", session_id="s5", track_id=1, lat=la_p2, lon=lo_p2, acc_m=24.0,
                    heading_deg=90.0, severity_votes={"medium": 2}, max_area_ratio=0.04,
                    mean_conf=0.8, frames_seen=3, exposure=0.8, observed_at=1035.0, geo_quality="medium",
                ))
                self.assertTrue(p_poor2["merged"])
                self.assertEqual(p_poor2["pothole_id"], p_poor1["pothole_id"])

                with self.assertRaises(ValueError):
                    repo.reset_all(confirm=False)
                repo.reset_all(confirm=True)
                self.assertEqual(len(repo.list_potholes()), 0)
            finally:
                repo.close()


class IngestApiTests(unittest.TestCase):
    def test_ingest_end_to_end_and_geo_endpoints(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            server, manager = build_server("127.0.0.1", 0, _FakeSeg(), _FakeCls(), "cpu", False, "CPU Test", out_root=td / "jobs")
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                frame = np.full((160, 200, 3), 120, dtype=np.uint8)
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                jpg = buf.tobytes()

                # Send 4 frames (min_frames=3 -> pothole confirmed & geo-committed)
                for i in range(4):
                    la, lo = offset_lat_lon(12.9716, 77.5946, i * 1.5, 90.0)
                    req = urllib.request.Request(
                        f"{base}/api/ingest/phone1?preset=close",
                        data=jpg,
                        method="POST",
                        headers={
                            "Content-Type": "image/jpeg",
                            "X-Lat": f"{la:.7f}",
                            "X-Lon": f"{lo:.7f}",
                            "X-Acc": "4.5",
                            "X-Heading": "90.0",
                            "X-Speed": "5.0",
                            "X-Ts": f"{1700000000.0 + i * 0.2:.2f}",
                        },
                    )
                    with urllib.request.urlopen(req) as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertIn("X-Proc-Ms", resp.headers)
                        payload = json.loads(resp.read().decode("utf-8"))
                        self.assertFalse(payload["dropped"])

                with urllib.request.urlopen(f"{base}/api/potholes.geojson") as resp:
                    gj = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(len(gj["features"]), 1)
                    props = gj["features"][0]["properties"]
                    self.assertEqual(props["severity"], "high")
                    self.assertEqual(props["obs_count"], 1)
                    pid = props["id"]

                with urllib.request.urlopen(f"{base}/api/potholes.csv") as resp:
                    csv_txt = resp.read().decode("utf-8")
                    self.assertIn(pid, csv_txt)

                with urllib.request.urlopen(f"{base}/api/crop/{pid}.jpg") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertGreater(len(resp.read()), 100)

                with urllib.request.urlopen(f"{base}/api/sessions") as resp:
                    sess_data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(len(sess_data["sessions"]), 1)

                # DELETE without confirm must return 400
                del_bad = urllib.request.Request(f"{base}/api/potholes", method="DELETE")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(del_bad)
                self.assertEqual(ctx.exception.code, 400)
                ctx.exception.close()

                # DELETE with confirm=true clears DB
                del_ok = urllib.request.Request(f"{base}/api/potholes?confirm=true", method="DELETE")
                with urllib.request.urlopen(del_ok) as resp:
                    self.assertEqual(resp.status, 200)
                with urllib.request.urlopen(f"{base}/api/potholes") as resp:
                    self.assertEqual(json.loads(resp.read().decode("utf-8"))["stats"]["total"], 0)
            finally:
                manager.shutdown()
                server.shutdown()
                server.server_close()

    def test_one_slot_queue_drops_stale_frame(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            server, manager = build_server("127.0.0.1", 0, _FakeSeg(delay_s=0.18), _FakeCls(), "cpu", False, "CPU Test", out_root=td / "jobs")
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                frame = np.zeros((120, 160, 3), dtype=np.uint8)
                _, buf = cv2.imencode(".jpg", frame)
                jpg = buf.tobytes()

                results = []

                def send_one():
                    req = urllib.request.Request(f"{base}/api/ingest/phone_burst", data=jpg, method="POST")
                    with urllib.request.urlopen(req) as resp:
                        results.append(json.loads(resp.read().decode("utf-8")))

                # Launch 4 overlapping bursts while worker holds GPU for 0.18 s on first frame
                threads = [threading.Thread(target=send_one) for _ in range(4)]
                threads[0].start()
                time.sleep(0.03)
                for th in threads[1:]:
                    th.start()
                for th in threads:
                    th.join()

                self.assertEqual(len(results), 4)
                dropped = [r for r in results if r.get("dropped")]
                self.assertGreaterEqual(len(dropped), 1)
            finally:
                manager.shutdown()
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
