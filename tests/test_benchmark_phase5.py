import json
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from app import build_server
from geo_db import GeoRepository, _grid_cell
from map_layers import build_deck_spec
from sim_phone_client import run_simulation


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
            xyxy = _FakeTensor([[40, 60, 120, 120]])
            conf = _FakeTensor([0.89])
            id = _FakeTensor([1])

            def __len__(self):
                return 1

        masks = SimpleNamespace(xy=[np.array([[40, 60], [120, 60], [120, 120], [40, 120]], dtype=np.float32)])
        return [SimpleNamespace(boxes=_Boxes(), masks=masks)]


class _FakeCls:
    def predict(self, crop, **kwargs):
        return [SimpleNamespace(names={0: "high", 1: "low", 2: "medium"}, probs=SimpleNamespace(top1=0))]


class Phase5BenchmarkAndSimTests(unittest.TestCase):
    def test_benchmark_5000_potholes_db_lookup_and_pydeck_build(self):
        with tempfile.TemporaryDirectory() as td:
            repo = GeoRepository(db_path=Path(td) / "bench.sqlite")
            try:
                now = time.time()
                rng = np.random.default_rng(42)
                rows = []
                for i in range(5000):
                    la = 12.95 + float(rng.uniform(0, 0.06))
                    lo = 77.57 + float(rng.uniform(0, 0.06))
                    cl, cn = _grid_cell(la, lo)
                    score = float(rng.uniform(25.0, 96.0))
                    b = "P1" if score >= 70 else "P2" if score >= 45 else "P3"
                    sev = "high" if b == "P1" else "medium" if b == "P2" else "low"
                    rows.append((
                        str(uuid.uuid4()), cl, cn, la, lo, 0.04, 5.0,
                        sev, json.dumps({sev: 3}), score, b, 1, 5,
                        now - 100.0, now - (i % 60), 0.04, 0.85, 5.0, 0.8,
                        "good", "simulated", "", 0.0, json.dumps(["bench"]), 0,
                    ))
                with repo._lock:
                    repo._conn.executemany(
                        """
                        INSERT INTO potholes(
                            id, cell_lat, cell_lon, lat, lon, weight_sum, acc_m,
                            severity, severity_votes_json, score, band,
                            obs_count, frames_seen_total, first_seen, last_seen,
                            max_area_ratio, mean_conf, conf_weight_sum, exposure,
                            geo_quality, gps_mode, best_crop_path, best_crop_score,
                            source_session_ids, dedup_merges
                        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        rows,
                    )
                    repo._conn.commit()

                # 1. Spatial candidate lookup latency at 5,000 rows
                t0 = time.perf_counter()
                with repo._lock:
                    for k in range(50):
                        repo._find_merge_candidate(12.97 + k * 0.0005, 77.59 + k * 0.0005, 5.0, 5.0)
                lookup_ms = ((time.perf_counter() - t0) * 1000.0) / 50.0
                self.assertLess(lookup_ms, 5.0)

                # 2. Full query + pydeck spec generation latency at 5,000 rows
                t1 = time.perf_counter()
                listed = repo.list_potholes()
                query_ms = (time.perf_counter() - t1) * 1000.0
                self.assertEqual(len(listed), 5000)
                self.assertLess(query_ms, 200.0)

                t2 = time.perf_counter()
                spec = build_deck_spec(repo)
                pydeck_ms = (time.perf_counter() - t2) * 1000.0
                self.assertEqual(spec["filtered_count"], 5000)
                self.assertLess(pydeck_ms, 800.0)
                print(f"\n[Benchmark 5,000 potholes] spatial_lookup={lookup_ms:.2f}ms, list={query_ms:.1f}ms, pydeck_spec={pydeck_ms:.1f}ms")
            finally:
                repo.close()

    def test_sim_phone_client_drop_retry_and_two_pass_merge(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            vid_path = td / "tiny.mp4"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (320, 240))
            for _ in range(18):
                writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
            writer.release()

            server, manager = build_server("127.0.0.1", 0, _FakeSeg(), _FakeCls(), "cpu", False, "CPU Test", out_root=td / "jobs")
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                summary = run_simulation(
                    server_url=f"http://127.0.0.1:{port}",
                    video_path=vid_path,
                    fps=10.0,
                    max_frames=6,
                    preset="close",
                    simulate_drop=True,
                    second_pass=True,
                )
                self.assertGreaterEqual(summary["connection_drops_retried"], 1)
                self.assertEqual(summary["passes"], 2)
                self.assertGreaterEqual(summary["frames_sent"], 10)
                # Two identical passes within 2.2 m should merge cleanly into 1 deduplicated pothole
                self.assertGreaterEqual(summary["db_stats"]["duplicates_merged"], 1)
                self.assertEqual(summary["db_stats"]["total"], 1)
            finally:
                manager.shutdown()
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
