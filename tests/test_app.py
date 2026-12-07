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
        self.predictor = SimpleNamespace(trackers=["stale"])

    def track(self, frame, **kwargs):
        class _Boxes:
            xyxy = _FakeTensor([[20, 20, 80, 60]])
            conf = _FakeTensor([0.88])
            id = _FakeTensor([1])

            def __len__(self):
                return 1

        masks = SimpleNamespace(xy=[np.array([[20, 20], [80, 20], [80, 60], [20, 60]], dtype=np.float32)])
        return [SimpleNamespace(boxes=_Boxes(), masks=masks)]


class _FakeCls:
    def predict(self, crop, **kwargs):
        return [SimpleNamespace(names={0: "high", 1: "low", 2: "medium"}, probs=SimpleNamespace(top1=0))]


class DragDropAppTests(unittest.TestCase):
    def test_upload_stream_status_and_downloads(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            vid_path = td / "tiny.mp4"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
            for _ in range(5):
                writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
            writer.release()

            seg = _FakeSeg()
            server, manager = build_server("127.0.0.1", 0, seg, _FakeCls(), "cpu", False, "CPU Test", out_root=td / "jobs")
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                # 1. Index page & /api/info
                with urllib.request.urlopen(base + "/") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn(b"Drag &amp; Drop", resp.read())
                with urllib.request.urlopen(base + "/api/info") as resp:
                    info = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(info["device_label"], "CPU Test")

                # 2. Upload dropped video
                payload = vid_path.read_bytes()
                req = urllib.request.Request(
                    base + "/api/upload?filename=tiny.mp4&preset=close&road_class=highway&conf=0.3",
                    data=payload,
                    method="POST",
                )
                with urllib.request.urlopen(req) as resp:
                    job_id = json.loads(resp.read().decode("utf-8"))["job_id"]

                # 3. Wait for processing completion and verify tracker reset cleared stale state
                status = None
                for _ in range(200):
                    with urllib.request.urlopen(f"{base}/api/status/{job_id}") as resp:
                        status = json.loads(resp.read().decode("utf-8"))
                    if status["state"] != "running":
                        break
                    time.sleep(0.05)

                self.assertEqual(seg.predictor.trackers, [])
                self.assertEqual(status["state"], "completed")
                self.assertEqual(status["frames_processed"], 5)
                self.assertEqual(status["unique_potholes"], 1)
                self.assertEqual(status["ranked"][0]["band"], "P1")
                self.assertTrue(status["reports_ready"])

                # 4. Verify MJPEG stream returns valid frame bytes
                with urllib.request.urlopen(f"{base}/stream/{job_id}") as resp:
                    chunk = resp.read(2048)
                    self.assertIn(b"--frame", chunk)
                    self.assertIn(b"Content-Type: image/jpeg", chunk)

                # 5. Verify downloadable CSV report
                with urllib.request.urlopen(f"{base}/api/download/{job_id}/priority_report.csv") as resp:
                    csv_text = resp.read().decode("utf-8")
                    self.assertIn("rank,track_id", csv_text)
                    self.assertIn(",high,classifier,", csv_text)
            finally:
                manager.shutdown()
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
