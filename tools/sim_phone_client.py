"""Simulated mobile phone dashcam + GPS client for end-to-end /api/ingest verification.

Mirrors the exact behavior of `src/mobile_ui.html`:
  * Reads frames from a road video (`videos/sample_video.mp4` by default)
  * Downscales each captured frame to 640 px wide JPEG (quality ~60)
  * Paces capture at target FPS (~6 fps) and drops frames cleanly if upload is in flight
  * Attaches synthetic corridor GPS trajectory headers (X-Lat, X-Lon, X-Acc, X-Heading, X-Speed, X-Ts)
  * Injects a configurable mid-run connection drop + automatic reconnect/retry (unless disabled)
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import ssl
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geo_ref import offset_lat_lon  # noqa: E402


def _make_corridor_gps(step_idx: int, total_steps: int, speed_mps: float = 9.0, fps: float = 6.0):
    """Generate a realistic gently curving urban corridor with deterministic coordinates."""
    dt = 1.0 / max(fps, 1.0)
    dist_m = step_idx * speed_mps * dt
    # Curve smoothly east -> northeast -> north over ~180 m
    base_lat, base_lon = 12.97160, 77.59460
    heading = (75.0 - 25.0 * (step_idx / max(total_steps, 1))) % 360.0
    lat, lon = offset_lat_lon(base_lat, base_lon, dist_m, heading)
    acc = 4.2 + 0.8 * math.sin(step_idx * 0.3)
    return lat, lon, acc, heading, speed_mps


def _downscale_jpeg(frame, target_w: int = 640, quality: int = 60) -> bytes:
    h, w = frame.shape[:2]
    if w > target_w:
        new_h = max(120, int(round(h * (target_w / float(w)))))
        frame = cv2.resize(frame, (target_w, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG frame")
    return buf.tobytes()


def run_simulation(
    server_url: str = "http://127.0.0.1:8000",
    video_path: Path | str = ROOT / "videos" / "sample_video.mp4",
    session_id: str = "sim_phone_01",
    fps: float = 6.0,
    max_frames: int = 0,
    preset: str = "dashcam",
    conf: float = 0.25,
    road_class: str = "arterial",
    simulate_drop: bool = True,
    second_pass: bool = False,
    insecure: bool = True,
) -> dict:
    parsed = urlparse(server_url)
    host = parsed.hostname or "127.0.0.1"
    use_https = parsed.scheme == "https"
    port = parsed.port or (443 if use_https else 80)

    vid = Path(video_path)
    if not vid.is_file():
        raise FileNotFoundError(f"Video not found: {vid}")

    # Load frames up front so capture pacing measures real network/GPU behavior rather than disk seek jitter
    cap = cv2.VideoCapture(str(vid))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vid}")
    raw_frames = []
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    stride = max(1, int(round(vid_fps / max(fps, 1.0))))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            raw_frames.append(_downscale_jpeg(frame))
            if max_frames > 0 and len(raw_frames) >= max_frames:
                break
        idx += 1
    cap.release()
    if not raw_frames:
        raise RuntimeError("No frames decoded from video")

    passes = [session_id] if not second_pass else [session_id, f"{session_id}_pass2"]

    e2e_latencies_ms: list[float] = []
    proc_times_ms: list[float] = []
    sent_frames = 0
    skipped_in_flight = 0
    server_dropped = 0
    drop_retries = 0
    total_bytes = 0
    detected_tracks_sum = 0

    ssl_ctx = ssl._create_unverified_context() if (use_https and insecure) else None

    def open_conn():
        if use_https:
            return http.client.HTTPSConnection(host, port, timeout=10, context=ssl_ctx)
        return http.client.HTTPConnection(host, port, timeout=10)

    t_run_start = time.perf_counter()

    for pass_idx, sid in enumerate(passes):
        in_flight = threading.Event()
        drop_injected = False
        drop_trigger_i = max(2, int(len(raw_frames) * 0.4))
        conn_lock = threading.Lock()
        holder = {"conn": open_conn()}

        def post_one(step_i: int, jpg_bytes: bytes):
            nonlocal sent_frames, server_dropped, drop_retries, drop_injected, total_bytes, detected_tracks_sum
            lat, lon, acc, hdg, spd = _make_corridor_gps(step_i, len(raw_frames), fps=fps)
            if pass_idx > 0:
                # Offset second survey pass cleanly within 2.5 m so Geo DB spatial merge deduplicates across sessions
                lat, lon = offset_lat_lon(lat, lon, 2.2, (hdg + 90.0) % 360.0)
            headers = {
                "Content-Type": "image/jpeg",
                "X-Lat": f"{lat:.7f}",
                "X-Lon": f"{lon:.7f}",
                "X-Acc": f"{acc:.1f}",
                "X-Heading": f"{hdg:.1f}",
                "X-Speed": f"{spd:.1f}",
                "X-Ts": f"{time.time():.3f}",
                "X-Gps-Mode": "simulated",
                "X-Road-Class": road_class,
                "X-Preset": preset,
                "X-Conf": str(conf),
                "X-Label": f"SimPhone {sid}",
            }

            for attempt in range(2):
                t0 = time.perf_counter()
                try:
                    with conn_lock:
                        if simulate_drop and pass_idx == 0 and not drop_injected and step_i >= drop_trigger_i and attempt == 0:
                            drop_injected = True
                            # Force an unexpected socket tear-down before request to test real client retry recovery
                            holder["conn"].close()
                            raise ConnectionResetError("Simulated mid-run Wi-Fi drop")
                        c = holder["conn"]
                        c.request("POST", f"/api/ingest/{sid}", body=jpg_bytes, headers=headers)
                        resp = c.getresponse()
                        body = resp.read()
                        proc_hdr = float(resp.headers.get("X-Proc-Ms") or 0.0)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    data = json.loads(body.decode("utf-8"))
                    sent_frames += 1
                    total_bytes += len(jpg_bytes)
                    e2e_latencies_ms.append(dt_ms)
                    proc_times_ms.append(proc_hdr or float(data.get("proc_ms", 0.0)))
                    if data.get("dropped"):
                        server_dropped += 1
                    else:
                        detected_tracks_sum = max(detected_tracks_sum, int(data.get("confirmed_tracks", 0)))
                    break
                except (OSError, http.client.HTTPException):
                    drop_retries += 1
                    with conn_lock:
                        try:
                            holder["conn"].close()
                        except Exception:
                            pass
                        holder["conn"] = open_conn()
                    time.sleep(0.05)

        period = 1.0 / max(fps, 1.0)
        for i, jpg in enumerate(raw_frames):
            tick_t = time.perf_counter()
            if in_flight.is_set():
                skipped_in_flight += 1
                time.sleep(max(0.0, period - (time.perf_counter() - tick_t)))
                continue

            in_flight.set()

            def worker(step_idx=i, payload=jpg):
                try:
                    post_one(step_idx, payload)
                finally:
                    in_flight.clear()

            th = threading.Thread(target=worker, daemon=True)
            th.start()
            # Wait briefly or until period expires so client ticks realistically at target fps
            th.join(timeout=period)
            rem = period - (time.perf_counter() - tick_t)
            if rem > 0:
                time.sleep(rem)

        # Wait final in-flight request cleanly
        for _ in range(100):
            if not in_flight.is_set():
                break
            time.sleep(0.05)
        holder["conn"].close()

    wall_s = max(1e-3, time.perf_counter() - t_run_start)

    # Fetch DB summary stats
    c_stat = open_conn()
    c_stat.request("GET", "/api/potholes")
    r_stat = c_stat.getresponse()
    db_data = json.loads(r_stat.read().decode("utf-8"))
    c_stat.close()

    sorted_e2e = sorted(e2e_latencies_ms)
    mean_e2e = round(sum(e2e_latencies_ms) / max(len(e2e_latencies_ms), 1), 1)
    p95_e2e = round(sorted_e2e[min(len(sorted_e2e) - 1, int(0.95 * len(sorted_e2e)))] if sorted_e2e else 0.0, 1)
    mean_proc = round(sum(proc_times_ms) / max(len(proc_times_ms), 1), 1)
    mb_per_hr = round((total_bytes / wall_s) * 3600.0 / (1024 * 1024), 1)

    return {
        "passes": len(passes),
        "frames_sampled_per_pass": len(raw_frames),
        "frames_sent": sent_frames,
        "frames_skipped_in_flight": skipped_in_flight,
        "server_dropped_frames": server_dropped,
        "connection_drops_retried": drop_retries,
        "duration_s": round(wall_s, 2),
        "effective_send_fps": round(sent_frames / wall_s, 1),
        "mean_e2e_ms": mean_e2e,
        "p95_e2e_ms": p95_e2e,
        "mean_server_proc_ms": mean_proc,
        "upload_mb": round(total_bytes / (1024 * 1024), 2),
        "estimated_upload_mb_per_hour": mb_per_hr,
        "db_stats": db_data.get("stats", {}),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--video", default=str(ROOT / "videos" / "sample_video.mp4"))
    ap.add_argument("--session-id", default="sim_phone_01")
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--preset", default="dashcam", choices=["dashcam", "close"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--road-class", default="arterial")
    ap.add_argument("--no-drop", action="store_true", help="disable mid-run connection drop simulation")
    ap.add_argument("--second-pass", action="store_true", help="run a 2nd survey pass 2.2 m offset to test spatial merging")
    args = ap.parse_args()

    res = run_simulation(
        server_url=args.url,
        video_path=args.video,
        session_id=args.session_id,
        fps=args.fps,
        max_frames=args.max_frames,
        preset=args.preset,
        conf=args.conf,
        road_class=args.road_class,
        simulate_drop=not args.no_drop,
        second_pass=args.second_pass,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
