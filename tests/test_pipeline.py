import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from depth_analysis import analyse, fit_plane
from infer_video import DEFAULT_TRACKER, PotholeSystem, _build_tracker, _merge_hybrid_dets, write_reports
from priority import ROAD_EXPOSURE, band, priority_score
from utils import device_arg, parse_ts, read_polygons, ts_key


class PriorityTests(unittest.TestCase):
    def test_priority_score_and_bands(self):
        # high=1.0, area=0.10 (sat=1.0), conf=1.0, highway=1.0 -> 100.0
        self.assertEqual(priority_score(2, 0.10, 1.0, ROAD_EXPOSURE["highway"]), 100.0)
        self.assertEqual(priority_score(0, 0.0, 0.0, 0.0), 14.9)
        self.assertEqual(band(70.0), "P1")
        self.assertEqual(band(69.9), "P2")
        self.assertEqual(band(45.0), "P2")
        self.assertEqual(band(44.9), "P3")

    def test_clamps_and_validates(self):
        self.assertEqual(priority_score(2, 0.5, 1.5, 1.2), 100.0)
        with self.assertRaises(ValueError):
            priority_score(5, 0.05, 0.8, 0.5)
        with self.assertRaises(ValueError):
            priority_score(1, -0.1, 0.8, 0.5)


class UtilsTests(unittest.TestCase):
    def test_timestamp_parsing(self):
        name = "20250305_142107_color_png.rf.abc123.jpg"
        dt = parse_ts(name)
        self.assertEqual((dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second), (2025, 3, 5, 14, 21, 7))
        self.assertEqual(ts_key(name), "20250305_142107")
        with self.assertRaises(ValueError):
            parse_ts("no_timestamp.jpg")

    def test_read_polygons_skips_boxes(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lbl.txt"
            p.write_text("0 0.5 0.5 0.2 0.2\n0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n")
            polys = read_polygons(p, 100, 200)
            self.assertEqual(len(polys), 1)
            cls_id, pts = polys[0]
            self.assertEqual(cls_id, 0)
            self.assertEqual(pts.shape, (4, 2))
            self.assertAlmostEqual(float(pts[1, 0]), 50.0)
            self.assertAlmostEqual(float(pts[2, 1]), 100.0)

    def test_device_arg(self):
        self.assertEqual(device_arg("0"), 0)
        self.assertEqual(device_arg("cpu"), "cpu")


class DepthAnalysisTests(unittest.TestCase):
    def test_analyse_tilted_plane_ignores_sentinels_and_measures_depth(self):
        h, w = 480, 640
        fx = fy = (w / 2.0) / math.tan(math.radians(65.0) / 2.0)
        cx, cy = w / 2.0, h / 2.0
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        u = (xx - cx) / fx
        v = (yy - cy) / fy

        # Tilted plane Z = 0.0*X + 0.25*Y + 900.0 (about 14 deg tilt)
        b_slope, c0 = 0.25, 900.0
        z_plane = c0 / (1.0 - b_slope * v)
        norm = math.sqrt(b_slope ** 2 + 1.0)
        depth = z_plane.copy()

        # Carve a 40 mm perpendicular-depth circular pothole centered at (320, 240)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (320, 240), 60, 1, -1)
        depth[mask > 0] += 40.0 * norm  # along z approx +40*norm gives ~40 mm perpendicular residual

        # Inject 0 and 65535 sentinel corruption in ring and inside mask
        depth[180:185, 250:260] = 65535.0
        depth[240:245, 320:325] = 0.0

        res = analyse(depth.astype(np.float32), mask, np.zeros_like(mask), fx, fy, ring_px=30, gap_px=6)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res["depth_p95_mm"], 40.0, delta=2.0)
        self.assertLess(res["plane_rmse_mm"], 0.5)
        self.assertGreater(res["coverage"], 0.95)
        self.assertAlmostEqual(res["tilt_deg"], math.degrees(math.atan(b_slope)), delta=0.5)

    def test_fit_plane_handles_sparse_points(self):
        xs = np.array([0, 1, 2, 0, 1, 2], dtype=float)
        ys = np.array([0, 0, 0, 1, 1, 1], dtype=float)
        z = 1000.0 + 0.5 * xs - 0.2 * ys
        coef, rmse = fit_plane(xs, ys, z)
        self.assertLess(rmse, 1e-6)
        self.assertAlmostEqual(float(coef[2]), 1000.0, places=3)


class _FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr)

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class _FakeSegModel:
    def __init__(self, detections_per_call):
        self._dets = list(detections_per_call)
        self._idx = 0

    def track(self, frame, **kwargs):
        dets = self._dets[min(self._idx, len(self._dets) - 1)]
        self._idx += 1
        if not dets:
            return [SimpleNamespace(boxes=None, masks=None)]
        class _Boxes:
            def __init__(self, ds):
                self.xyxy = _FakeTensor([d["box"] for d in ds])
                self.conf = _FakeTensor([d["conf"] for d in ds])
                self.id = None if any(d["id"] is None for d in ds) else _FakeTensor([d["id"] for d in ds])
                self._n = len(ds)
            def __len__(self):
                return self._n
        masks = SimpleNamespace(xy=[np.asarray(d["poly"], dtype=np.float32) for d in dets])
        return [SimpleNamespace(boxes=_Boxes(dets), masks=masks)]


class _FakeClsModel:
    def predict(self, crop, **kwargs):
        return [SimpleNamespace(names={0: "high", 1: "low", 2: "medium"}, probs=SimpleNamespace(top1=0))]


class InferVideoTests(unittest.TestCase):
    def test_roi_filtering_gps_and_reports(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            gps = td / "gps.csv"
            gps.write_text("time_s,lat,lon\n2.0,12.9720,77.5950\n0.0,12.9700,77.5930\n")

            args = SimpleNamespace(
                source="dummy.mp4",
                weights="seg.pt",
                severity_weights="cls.pt",
                conf=0.3,
                iou=0.5,
                imgsz=640,
                tracker="bytetrack.yaml",
                min_frames=2,
                cls_every=1,
                roi_top=0.5,
                roi_bottom=1.0,
                max_area_ratio=0.45,
                min_area_ratio=0.0002,
                area_thresholds=[0.08, 0.20],
                road_class="highway",
                exposure=None,
                gps_csv=str(gps),
            )
            # Frame 200x100 (W=200, H=100), ROI y_top=50 -> ROI is 200x50
            # Include one giant oversized hallucination (>45% frame) and one valid pothole
            det = [
                {"id": 1, "conf": 0.9, "box": [0, 0, 195, 49], "poly": [[0, 0], [195, 0], [195, 49], [0, 49]]},
                {"id": 2, "conf": 0.85, "box": [20, 10, 70, 40], "poly": [[20, 10], [70, 10], [70, 40], [20, 40]]},
            ]
            system = PotholeSystem(_FakeSegModel([det, det]), _FakeClsModel(), args, (200, 100), 10.0, device="cpu")
            frame = np.zeros((100, 200, 3), dtype=np.uint8)
            system.step(frame, 0, 0.0)
            system.step(frame, 1, 1.0)

            self.assertEqual(system.filtered_oversized, 2)
            self.assertEqual(len(system.confirmed()), 1)
            tr = system.confirmed()[0]
            self.assertEqual(tr.tid, 2)
            self.assertAlmostEqual(tr.lat, 12.9700, places=4)

            out_dir = td / "out"
            ranked, summary = write_reports(system, out_dir, 10.0, 0.5, 2)
            self.assertEqual(summary["unique_potholes"], 1)
            self.assertEqual(ranked[0]["severity"], "high")
            self.assertEqual(ranked[0]["band"], "P1")
            self.assertTrue((out_dir / "priority_report.csv").is_file())
            self.assertTrue((out_dir / "priority_report.geojson").is_file())
            geo = json.loads((out_dir / "priority_report.geojson").read_text())
            self.assertEqual(len(geo["features"]), 1)

    def test_untracked_detections_visible_and_botsort_config_loads(self):
        tracker = _build_tracker(DEFAULT_TRACKER, 30.0)
        self.assertLessEqual(float(tracker.args.track_high_thresh), 0.16)
        self.assertLessEqual(float(tracker.args.new_track_thresh), 0.16)

        args = SimpleNamespace(
            source="dummy.mp4",
            weights="seg.pt",
            severity_weights="cls.pt",
            conf=0.18,
            iou=0.55,
            imgsz=960,
            tracker=DEFAULT_TRACKER,
            min_frames=2,
            cls_every=1,
            roi_top=0.0,
            roi_bottom=1.0,
            max_area_ratio=0.55,
            min_area_ratio=0.0001,
            area_thresholds=[0.08, 0.20],
            road_class="arterial",
            exposure=None,
            gps_csv=None,
        )
        untracked = [
            {"id": None, "conf": 0.42, "box": [30, 30, 90, 70], "poly": [[30, 30], [90, 30], [90, 70], [30, 70]]},
        ]
        system = PotholeSystem(_FakeSegModel([untracked]), None, args, (200, 100), 10.0, device="cpu")
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        out = system.step(frame, 0, 0.0)
        self.assertEqual(len(system.last_step_detections), 1)
        self.assertIsNone(system.last_step_detections[0]["track_id"])
        self.assertGreater(int(out.sum()), 0)
        self.assertEqual(len(system.confirmed()), 0)

    def test_merge_hybrid_dets_prefers_polygons_and_filters_mud_blobs(self):
        # 200x100 frame: giant low-conf poly hallucination (>25% area, conf<0.4) should be dropped
        mud_blob = {
            "box": [0.0, 0.0, 180.0, 60.0],
            "conf": 0.25,
            "poly": np.array([[0, 0], [180, 0], [180, 60], [0, 60]], dtype=np.float32),
        }
        good_poly = {
            "box": [10.0, 10.0, 50.0, 40.0],
            "conf": 0.55,
            "poly": np.array([[15, 10], [45, 10], [50, 35], [10, 40]], dtype=np.float32),
        }
        overlapping_comb = {
            "box": [8.0, 8.0, 52.0, 42.0],
            "conf": 0.72,
            "poly": np.array([[8, 8], [52, 8], [52, 42], [8, 42]], dtype=np.float32),
        }
        missed_comb = {
            "box": [120.0, 20.0, 160.0, 45.0],
            "conf": 0.41,
            "poly": np.array([[120, 20], [160, 20], [160, 45], [120, 45]], dtype=np.float32),
        }
        distant_tile = {
            "box": [90.0, 5.0, 110.0, 15.0],
            "conf": 0.28,
            "poly": np.array([[90, 5], [110, 5], [110, 15], [90, 15]], dtype=np.float32),
        }
        kept = _merge_hybrid_dets([mud_blob, good_poly], [overlapping_comb, missed_comb], [distant_tile], (200, 100))
        boxes = [k["box"] for k in kept]
        self.assertEqual(len(kept), 3)
        self.assertIn(good_poly["box"], boxes)
        self.assertNotIn(overlapping_comb["box"], boxes)
        self.assertIn(missed_comb["box"], boxes)
        self.assertIn(distant_tile["box"], boxes)


if __name__ == "__main__":
    unittest.main()
