import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from app import build_server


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
            xyxy = _FakeTensor([[25, 30, 95, 90]])
            conf = _FakeTensor([0.90])
            id = _FakeTensor([1])

            def __len__(self):
                return 1

        masks = SimpleNamespace(xy=[np.array([[25, 30], [95, 30], [95, 90], [25, 90]], dtype=np.float32)])
        return [SimpleNamespace(boxes=_Boxes(), masks=masks)]


class _FakeCls:
    def predict(self, crop, **kwargs):
        return [SimpleNamespace(names={0: "high", 1: "low", 2: "medium"}, probs=SimpleNamespace(top1=0))]


class UiPhase4Tests(unittest.TestCase):
    def test_route_upload_video_with_simulated_route_and_work_order(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            vid_path = td / "corridor.mp4"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (200, 160))
            for _ in range(5):
                writer.write(np.zeros((160, 200, 3), dtype=np.uint8))
            writer.release()

            server, manager = build_server("127.0.0.1", 0, _FakeSeg(), _FakeCls(), "cpu", False, "CPU Test", out_root=td / "jobs")
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                # 1. Stage a GPX route marked simulated
                gpx = (
                    '<?xml version="1.0"?><gpx><trk><trkseg>'
                    '<trkpt lat="12.9716" lon="77.5946"></trkpt>'
                    '<trkpt lat="12.9722" lon="77.5956"></trkpt>'
                    '</trkseg></trk></gpx>'
                ).encode("utf-8")
                req_r = urllib.request.Request(f"{base}/api/route-upload?gps_mode=simulated", data=gpx, method="POST")
                with urllib.request.urlopen(req_r) as resp:
                    rdata = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(rdata["points_count"], 2)
                self.assertEqual(rdata["gps_mode"], "simulated")

                # 2. Upload video referencing staged route_id -> feeds map DB
                req_u = urllib.request.Request(
                    f"{base}/api/upload?filename=corridor.mp4&preset=close&road_class=highway&route_id={rdata['route_id']}",
                    data=vid_path.read_bytes(),
                    method="POST",
                )
                with urllib.request.urlopen(req_u) as resp:
                    job_id = json.loads(resp.read().decode("utf-8"))["job_id"]

                for _ in range(200):
                    with urllib.request.urlopen(f"{base}/api/status/{job_id}") as resp:
                        st = json.loads(resp.read().decode("utf-8"))
                    if st["state"] != "running":
                        break
                    time.sleep(0.04)

                self.assertEqual(st["state"], "completed")
                self.assertEqual(st["gps_mode"], "simulated")

                # 3. Verify pothole appears in Geo DB and printable Work-Order HTML
                with urllib.request.urlopen(f"{base}/api/potholes") as resp:
                    pdata = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(pdata["stats"]["total"], 1)
                self.assertTrue(pdata["stats"]["has_simulated"])
                self.assertEqual(pdata["potholes"][0]["gps_mode"], "simulated")

                with urllib.request.urlopen(f"{base}/api/work-order.html") as resp:
                    self.assertEqual(resp.status, 200)
                    wo_html = resp.read().decode("utf-8")
                    self.assertIn("SIMULATED GPS", wo_html)
                    self.assertIn("/api/crop/", wo_html)
                    self.assertIn("maps?q=", wo_html)

                # 4. Also verify dashboard root UI contains required controls & badges
                with urllib.request.urlopen(f"{base}/") as resp:
                    root_html = resp.read().decode("utf-8")
                    self.assertIn("Connect Phone (QR)", root_html)
                    self.assertIn("Reset Map DB", root_html)
                    self.assertIn("Printable Work-Order Report", root_html)
            finally:
                manager.shutdown()
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
