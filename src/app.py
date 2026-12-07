"""Real-time browser drag-and-drop server for pothole detection & prioritization.

Launch:
  python src/app.py --open

Features:
  * Drag and drop any road video (.mp4, .avi, .mov, .mkv, .webm) in the browser
  * Real-time MJPEG annotated stream (YOLO26-seg + ByteTrack + RGB severity)
  * Live-updating repair priority table (P1 / P2 / P3) & downloadable CSV / JSON / MP4
  * Zero external web-framework dependencies (pure stdlib ThreadingHTTPServer)
"""
from __future__ import annotations

import argparse
import datetime
import html as html_lib
import json
import math
import ssl
import sys
import threading
import time
import uuid
import webbrowser
from collections import Counter
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pydeck as pdk

from geo_db import DEFAULT_MERGE_RADIUS_M, GeoRepository
from geo_ref import (
    DEFAULT_CAMERA_HEIGHT_M,
    DEFAULT_CAMERA_PITCH_DEG,
    DEFAULT_HFOV_DEG,
    GpsFilter,
    bearing_deg,
    interpolate_polyline_at_time,
    parse_gpx_points,
    parse_route_csv,
)
from infer_video import DEFAULT_POLY_WEIGHTS, DEFAULT_TRACKER, PotholeSystem, draw_hud, write_reports
from ingest import LiveIngestManager, sync_system_tracks_to_repo
from map_layers import build_deck_spec
from priority import ROAD_EXPOSURE, band, priority_score
from ssl_utils import ascii_qr, ensure_self_signed_cert, get_lan_ips, svg_qr, wrap_server_ssl
from utils import ROOT, SEV_NAMES, device_arg

WEB_UI_PATH = Path(__file__).resolve().parent / "web_ui.html"
MOBILE_UI_PATH = Path(__file__).resolve().parent / "mobile_ui.html"
MAP_HTML_PATH = Path(__file__).resolve().parent / "static" / "map.html"
HERO_BG_PATH = Path(__file__).resolve().parent / "static" / "hero-bg.webp"
VENDOR_BUNDLE_PATH = Path(__file__).resolve().parent / "static" / "vendor" / "deck-bundle.js"
PYDECK_BUNDLE_PATH = Path(pdk.__file__).resolve().parent / "nbextension" / "static" / "index.js"
ALLOWED_DOWNLOADS = {"priority_report.csv", "detections.csv", "summary.json", "annotated.mp4", "priority_report.geojson"}
PRESETS = {
    "dashcam": {"roi_top": 0.15, "roi_bottom": 1.0, "max_area_ratio": 0.50},
    "close": {"roi_top": 0.0, "roi_bottom": 1.0, "max_area_ratio": 0.65},
}


def reset_ultralytics_trackers(seg_model) -> None:
    """Clear Ultralytics predictor tracker state and global track ID counter between videos."""
    predictor = getattr(seg_model, "predictor", None)
    if predictor is not None and hasattr(predictor, "trackers"):
        predictor.trackers = []
    try:
        from ultralytics.trackers.basetrack import BaseTrack

        BaseTrack.reset_id()
    except Exception:  # noqa: BLE001
        pass


def live_ranked_rows(system: PotholeSystem) -> list[dict]:
    """Snapshot current confirmed tracks sorted by repair priority without disk I/O."""
    rows = []
    for t in system.confirmed():
        lvl = system.level_of(t)
        mean_conf = t.conf_sum / max(t.n, 1)
        score = priority_score(lvl, t.max_area, mean_conf, system.exposure)
        rows.append({
            "track_id": t.tid,
            "first_time_s": round(t.first_t, 2),
            "frames_seen": t.n,
            "mean_conf": round(mean_conf, 3),
            "max_area_pct": round(100.0 * t.max_area, 2),
            "severity": SEV_NAMES[lvl],
            "priority": score,
            "band": band(score),
        })
    return sorted(rows, key=lambda r: (-r["priority"], r["track_id"]))


@dataclass
class JobState:
    job_id: str
    label: str
    out_dir: Path
    total_frames: int = 0
    frames_processed: int = 0
    fps: float = 0.0
    model_ms: float = 0.0
    filtered_oversized: int = 0
    state: str = "running"
    error: str = ""
    reports_ready: bool = False
    ranked: list[dict] = field(default_factory=list)
    by_severity: dict[str, int] = field(default_factory=dict)
    by_band: dict[str, int] = field(default_factory=dict)
    latest_jpeg: bytes | None = None
    gps_mode: str = "real"
    gps_filter: GpsFilter = field(default_factory=GpsFilter)
    committed_sigs: dict = field(default_factory=dict)
    stop_event: threading.Event = field(default_factory=threading.Event)
    frame_cond: threading.Condition = field(default_factory=threading.Condition)
    lock: threading.Lock = field(default_factory=threading.Lock)


class InferenceManager:
    """Coordinates GPU model inference across video jobs and live ingest sessions."""

    def __init__(
        self,
        seg_model,
        cls_model,
        device,
        half: bool,
        device_label: str,
        out_root: Path | None = None,
        geo_repo: GeoRepository | None = None,
        poly_model=None,
    ):
        self.seg = seg_model
        self.poly_seg = poly_model
        self.cls = cls_model
        self.device = device
        self.half = half
        self.device_label = device_label
        self.out_root = out_root or (ROOT / "runs" / "infer")
        self.server_meta: dict = {"scheme": "http", "host": "127.0.0.1", "port": 8000, "https_enabled": False}
        if geo_repo is not None:
            self.geo_repo = geo_repo
        elif out_root is not None:
            self.geo_repo = GeoRepository(db_path=Path(out_root).parent / "geo" / "potholes.sqlite")
        else:
            self.geo_repo = GeoRepository()
        self.jobs: dict[str, JobState] = {}
        self.staged_routes: dict[str, dict] = {}
        self.current_job: JobState | None = None
        self.manager_lock = threading.Lock()
        self._job_cond = threading.Condition(self.manager_lock)
        self._pending_job: tuple[JobState, str | int, dict] | None = None
        self._pending_warmup: tuple | None = None
        self._job_busy = False
        self._shutdown_worker = False
        self.gpu_lock = threading.Lock()
        self.ingest = LiveIngestManager(seg_model, cls_model, device, half, self.geo_repo, self.gpu_lock, poly_model=poly_model)
        self.worker_thread = threading.Thread(target=self._video_worker_loop, name="VideoInferenceGPU", daemon=True)
        self.worker_thread.start()

    def warmup(self) -> None:
        """Warm CUDA/cuDNN predictor graphs directly on the persistent video worker thread."""
        if getattr(self.seg, "callbacks", None) is None or not callable(getattr(self.seg, "predict", None)):
            return
        done = threading.Event()

        def _do_warm():
            blank = np.zeros((612, 1280, 3), dtype=np.uint8)
            fp_kw = {"quantize": 16} if self.half else {}
            with self.gpu_lock:
                self.seg.predict(blank, imgsz=960, device=self.device, verbose=False, **fp_kw)
                self.seg.predict(blank[:288, :972], imgsz=640, device=self.device, verbose=False, **fp_kw)
                if self.poly_seg is not None:
                    self.poly_seg.predict(blank, imgsz=640, device=self.device, verbose=False, **fp_kw)
                if self.cls is not None:
                    self.cls.predict(blank[:224, :224], imgsz=224, device=self.device, verbose=False, **fp_kw)

        with self._job_cond:
            self._pending_warmup = (_do_warm, done)
            self._job_cond.notify_all()
        done.wait(timeout=30.0)

    def _video_worker_loop(self) -> None:
        while True:
            task = None
            warm = None
            with self._job_cond:
                while not self._shutdown_worker and self._pending_job is None and self._pending_warmup is None:
                    self._job_cond.wait(timeout=0.5)
                if self._shutdown_worker:
                    break
                if self._pending_warmup is not None:
                    warm = self._pending_warmup
                    self._pending_warmup = None
                elif self._pending_job is not None:
                    task = self._pending_job
                    self._pending_job = None
                    self._job_busy = True
            if warm is not None:
                fn, done_ev = warm
                try:
                    fn()
                finally:
                    done_ev.set()
            elif task is not None:
                job, source, params = task
                try:
                    self._run_job(job, source, params)
                finally:
                    with self._job_cond:
                        self._job_busy = False
                        self._job_cond.notify_all()

    def start_job(self, source: str | int, label: str, params: dict) -> JobState:
        with self._job_cond:
            if self.current_job is not None and self.current_job.state == "running":
                self.current_job.stop_event.set()
            deadline = time.perf_counter() + 5.0
            while self._job_busy and time.perf_counter() < deadline:
                self._job_cond.wait(timeout=0.2)

            job_id = uuid.uuid4().hex[:8]
            out_dir = self.out_root / f"live_{job_id}"
            out_dir.mkdir(parents=True, exist_ok=True)
            job = JobState(job_id=job_id, label=label, out_dir=out_dir)
            self.jobs[job_id] = job
            self.current_job = job
            self._pending_job = (job, source, params)
            self._job_cond.notify_all()
            return job

    def stop_job(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if job is None:
            return False
        job.stop_event.set()
        with job.frame_cond:
            job.frame_cond.notify_all()
        return True

    def shutdown(self, timeout: float = 5.0) -> None:
        if self.current_job is not None:
            self.stop_job(self.current_job.job_id)
        with self._job_cond:
            self._shutdown_worker = True
            self._job_cond.notify_all()
        if self.worker_thread is not None and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=timeout)
        self.ingest.shutdown(timeout=timeout)
        self.geo_repo.close()

    def _run_job(self, job: JobState, source: str | int, params: dict):
        preset = PRESETS.get(params.get("preset", "dashcam"), PRESETS["dashcam"])
        road_class = params.get("road_class", "arterial")
        if road_class not in ROAD_EXPOSURE:
            road_class = "arterial"
        conf = max(0.05, min(0.95, float(params.get("conf", 0.18))))
        iou = max(0.25, min(0.85, float(params.get("iou", 0.55))))
        imgsz = max(320, min(1280, int(float(params.get("imgsz", 960)))))
        min_frames = max(1, int(float(params.get("min_frames", 2))))
        tracker_cfg = str(params.get("tracker") or DEFAULT_TRACKER)
        hybrid_param = params.get("hybrid")
        hybrid = (self.poly_seg is not None) if hybrid_param is None else (str(hybrid_param).lower() in {"1", "true", "yes"})
        tile_param = params.get("horizon_tile")
        horizon_tile = (not isinstance(source, int)) if tile_param is None else (str(tile_param).lower() in {"1", "true", "yes"})
        model_mode = str(params.get("model_mode") or "combined")
        roi_top = float(params.get("roi_top", preset["roi_top"]))
        roi_bottom = float(params.get("roi_bottom", preset["roi_bottom"]))
        max_area_ratio = float(params.get("max_area_ratio", preset["max_area_ratio"]))

        cam_h = float(params.get("camera_height_m", DEFAULT_CAMERA_HEIGHT_M))
        cam_pitch = float(params.get("camera_pitch_deg", DEFAULT_CAMERA_PITCH_DEG))
        hfov = float(params.get("hfov_deg", DEFAULT_HFOV_DEG))
        merge_r = float(params.get("merge_radius_m", DEFAULT_MERGE_RADIUS_M))
        privacy_blur = str(params.get("privacy_blur", "false")).lower() in {"1", "true", "yes"}
        sim_speed = float(params.get("sim_speed_mps", 8.0))

        # Parse optional route polyline, staged route_id, or GPS CSV
        gps_csv_path = params.get("gps_csv")
        route_pts = params.get("route_points") or []
        staged_mode = None
        route_id = params.get("route_id")
        if not route_pts and route_id and route_id in self.staged_routes:
            staged = self.staged_routes[route_id]
            route_pts = staged["points"]
            staged_mode = staged.get("gps_mode")
        if not route_pts and params.get("route_text"):
            txt = str(params["route_text"])
            route_pts = parse_gpx_points(txt) if "<gpx" in txt.lower() else parse_route_csv(txt)
        if not route_pts and gps_csv_path and Path(str(gps_csv_path)).is_file():
            route_pts = parse_route_csv(Path(str(gps_csv_path)).read_text(encoding="utf-8", errors="ignore"))

        gps_mode = str(params.get("gps_mode") or staged_mode or ("simulated" if route_pts and not gps_csv_path else "real"))
        if gps_mode not in {"real", "simulated"}:
            gps_mode = "real"
        with job.lock:
            job.gps_mode = gps_mode

        static_lat = params.get("static_lat")
        static_lon = params.get("static_lon")
        source_type = "webcam" if isinstance(source, int) else ("simulated_drive" if gps_mode == "simulated" else "video")
        self.geo_repo.start_session(
            session_id=job.job_id,
            source_type=source_type,
            label=job.label,
            gps_mode=gps_mode,
            road_class=road_class,
            exposure=ROAD_EXPOSURE[road_class],
        )

        args = SimpleNamespace(
            source=str(source),
            weights="weights/pothole_seg_best.pt",
            severity_weights="weights/severity_best.pt",
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            tracker=tracker_cfg,
            hybrid=hybrid,
            horizon_tile=horizon_tile,
            model_mode=model_mode,
            min_frames=min_frames,
            cls_every=8,
            roi_top=roi_top,
            roi_bottom=roi_bottom,
            max_area_ratio=max_area_ratio,
            min_area_ratio=0.0001,
            area_thresholds=[0.08, 0.20],
            road_class=road_class,
            exposure=None,
            gps_csv=gps_csv_path,
        )

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            with job.lock:
                job.state = "error"
                job.error = f"Cannot open video source: {source}"
            with job.frame_cond:
                job.frame_cond.notify_all()
            return

        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        fps_in = cap.get(cv2.CAP_PROP_FPS)
        if not fps_in or math.isnan(fps_in) or fps_in <= 0:
            fps_in = 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not isinstance(source, int) else 0
        with job.lock:
            job.total_frames = max(0, total)

        writer = cv2.VideoWriter(
            str(job.out_dir / "annotated.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps_in,
            (W, H),
        )

        with self.gpu_lock:
            reset_ultralytics_trackers(self.seg)
            system = PotholeSystem(self.seg, self.cls, args, (W, H), fps_in, half=self.half, device=self.device, poly_model=self.poly_seg)
            ema, idx = 0.0, 0
            t_start = time.perf_counter()
            last_gps_push = -1.0
            try:
                while not job.stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    tf = time.perf_counter()
                    t_s = idx / fps_in if not isinstance(source, int) else tf - t_start
                    now_wall = time.time()

                    # Feed simulated route / CSV / static GPS into job's GpsFilter & vehicle_trail
                    if route_pts and (last_gps_push < 0 or (t_s - last_gps_push) >= 0.25 or len(route_pts) <= 5):
                        la, lo, hdg = interpolate_polyline_at_time(route_pts, t_s, speed_mps=sim_speed)
                        with job.lock:
                            fix = job.gps_filter.update(la, lo, acc_m=3.0, heading_deg=hdg, speed_mps=sim_speed, ts=now_wall, gps_mode=gps_mode)
                        if fix is not None:
                            self.geo_repo.record_vehicle_point(job.job_id, fix.lat, fix.lon, fix.acc_m, fix.heading_deg, fix.speed_mps, fix.ts, fix.gps_mode)
                            self.geo_repo.update_session_progress(job.job_id, frames_processed=idx + 1, distance_m=job.gps_filter.total_distance_m)
                        last_gps_push = t_s
                    elif static_lat is not None and static_lon is not None and last_gps_push < 0:
                        with job.lock:
                            fix = job.gps_filter.update(static_lat, static_lon, acc_m=5.0, heading_deg=params.get("static_heading"), speed_mps=0.0, ts=now_wall, gps_mode=gps_mode)
                        if fix is not None:
                            self.geo_repo.record_vehicle_point(job.job_id, fix.lat, fix.lon, fix.acc_m, fix.heading_deg, 0.0, fix.ts, fix.gps_mode)
                        last_gps_push = t_s

                    out = system.step(frame, idx, t_s)
                    dt = max(time.perf_counter() - tf, 1e-6)
                    ema = 1.0 / dt if ema == 0.0 else 0.9 * ema + 0.1 * (1.0 / dt)

                    with job.lock:
                        if job.gps_filter.accepted_fixes > 0:
                            sync_system_tracks_to_repo(
                                system=system,
                                repo=self.geo_repo,
                                session_id=job.job_id,
                                gps_filter=job.gps_filter,
                                committed_sigs=job.committed_sigs,
                                camera_height_m=cam_h,
                                camera_pitch_deg=cam_pitch,
                                hfov_deg=hfov,
                                merge_radius_m=merge_r,
                                privacy_blur=privacy_blur,
                                now_wall=now_wall,
                            )

                    draw_hud(out, ema, system)
                    writer.write(out)

                    ok_jpg, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    ranked = live_ranked_rows(system)
                    with job.lock:
                        job.frames_processed = idx + 1
                        job.fps = round(ema, 1)
                        job.model_ms = round(system.model_ms, 1)
                        job.filtered_oversized = system.filtered_oversized
                        job.ranked = ranked
                        job.by_severity = dict(Counter(r["severity"] for r in ranked))
                        job.by_band = dict(Counter(r["band"] for r in ranked))
                        if ok_jpg:
                            job.latest_jpeg = buf.tobytes()
                    with job.frame_cond:
                        job.frame_cond.notify_all()
                    idx += 1
            except Exception as exc:  # noqa: BLE001
                with job.lock:
                    job.state = "error"
                    job.error = str(exc)
            finally:
                wall = time.perf_counter() - t_start
                cap.release()
                writer.release()

            if job.state != "error":
                with job.lock:
                    if job.gps_filter.accepted_fixes > 0:
                        sync_system_tracks_to_repo(
                            system=system,
                            repo=self.geo_repo,
                            session_id=job.job_id,
                            gps_filter=job.gps_filter,
                            committed_sigs=job.committed_sigs,
                            camera_height_m=cam_h,
                            camera_pitch_deg=cam_pitch,
                            hfov_deg=hfov,
                            merge_radius_m=merge_r,
                            privacy_blur=privacy_blur,
                            now_wall=time.time(),
                        )
                    dist_m = job.gps_filter.total_distance_m
                self.geo_repo.update_session_progress(job.job_id, frames_processed=idx, distance_m=dist_m, ended=True)
                write_reports(system, job.out_dir, fps_in, wall, idx)
                with job.lock:
                    job.state = "stopped" if job.stop_event.is_set() else "completed"
                    job.reports_ready = True
            with job.frame_cond:
                job.frame_cond.notify_all()


def _render_work_order_html(rows: list[dict], stats: dict) -> str:
    """Build a printable HTML repair work-order sheet ordered P1 -> P2 -> P3."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    sim_banner = (
        '<div style="background:#fef3c7;border:1px solid #f59e0b;color:#78350f;padding:8px 12px;'
        'border-radius:8px;font-weight:700;margin-bottom:14px;">SIMULATED GPS DATA INCLUDED — DEMO ONLY</div>'
        if stats.get("has_simulated")
        else ""
    )
    cards = []
    for r in rows:
        band_cls = html_lib.escape(str(r["band"]))
        badge_bg = {"P1": "#fee2e2;color:#991b1b", "P2": "#fef3c7;color:#92400e", "P3": "#dcfce7;color:#166534"}.get(band_cls, "#f1f5f9")
        sim_tag = ' <span style="background:#f3e8ff;color:#6b21a8;padding:2px 6px;border-radius:4px;font-size:11px;font-weight:700;">SIMULATED GPS</span>' if r.get("gps_mode") == "simulated" else ""
        crop_html = (
            f'<img src="{html_lib.escape(r["crop_url"])}" alt="Crop #{r["rank"]}" style="width:128px;height:88px;object-fit:cover;border-radius:6px;border:1px solid #cbd5e1;" />'
            if r.get("crop_url")
            else '<div style="width:128px;height:88px;border:1px dashed #cbd5e1;border-radius:6px;display:flex;align-items:center;justify-content:center;color:#64748b;font-size:11px;">No crop</div>'
        )
        t_last = datetime.datetime.fromtimestamp(float(r["last_seen"])).strftime("%Y-%m-%d %H:%M")
        gmaps = f"https://www.google.com/maps?q={r['lat']},{r['lon']}"
        cards.append(
            f'<tr>'
            f'<td><strong>#{r["rank"]}</strong></td>'
            f'<td><span style="padding:3px 8px;border-radius:6px;font-weight:700;background:{badge_bg};">{band_cls}</span>{sim_tag}</td>'
            f'<td><strong>{r["score"]:.1f}</strong><br/><small>{html_lib.escape(str(r["severity"]))} ({r["max_area_pct"]}%)</small></td>'
            f'<td>{crop_html}</td>'
            f'<td><code>{r["lat"]:.6f}, {r["lon"]:.6f}</code><br/><a href="{gmaps}" target="_blank" rel="noopener">Open in Google Maps</a><br/><small>Geo: {html_lib.escape(str(r["geo_quality"]))} (&plusmn;{r["acc_m"]}m)</small></td>'
            f'<td>{r["obs_count"]} obs ({r["dedup_merges"]} merged)<br/><small>Last: {t_last}</small></td>'
            f'<td><span style="display:inline-block;width:16px;height:16px;border:1px solid #475569;border-radius:3px;"></span> Repaired</td>'
            f'</tr>'
        )
    table_body = "\n".join(cards) if cards else '<tr><td colspan="7" style="text-align:center;padding:24px;color:#64748b;">No geo-referenced potholes recorded yet.</td></tr>'
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        "<title>Municipal Pothole Repair Work-Order Report</title>"
        "<style>"
        "body{font-family:'Segoe UI',system-ui,sans-serif;color:#0f172a;margin:24px;max-width:1100px;}"
        "header{display:flex;justify-content:space-between;align-items:center;border-bottom:2px solid #0f172a;padding-bottom:12px;margin-bottom:16px;}"
        ".stats{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:14px;}"
        ".stat{background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;padding:8px 14px;font-size:13px;}"
        "table{width:100%;border-collapse:collapse;font-size:13px;}th,td{padding:8px 10px;border-bottom:1px solid #cbd5e1;text-align:left;vertical-align:middle;}"
        "th{background:#f1f5f9;text-transform:uppercase;font-size:11px;letter-spacing:0.4px;}"
        "@media print{.no-print{display:none;} body{margin:10px;}}"
        "</style></head><body>"
        "<header><div><h1 style='margin:0;font-size:20px;'>Road Damage Repair Work-Order Queue</h1>"
        f"<div style='font-size:12px;color:#475569;'>Generated {now_str} &bull; Priority P1 (&ge;70 urgent) &rarr; P2 (&ge;45 scheduled) &rarr; P3 (&lt;45 monitor)</div></div>"
        "<button class='no-print' onclick='window.print()' style='padding:8px 16px;font-weight:700;cursor:pointer;'>Print / Save PDF</button></header>"
        + sim_banner
        + f"<div class='stats'><div class='stat'><strong>Total:</strong> {stats.get('total', 0)}</div>"
          f"<div class='stat'><strong>P1 Urgent:</strong> {stats.get('p1', 0)}</div>"
          f"<div class='stat'><strong>P2 Scheduled:</strong> {stats.get('p2', 0)}</div>"
          f"<div class='stat'><strong>P3 Monitor:</strong> {stats.get('p3', 0)}</div>"
          f"<div class='stat'><strong>Merged Duplicates:</strong> {stats.get('duplicates_merged', 0)}</div>"
          f"<div class='stat'><strong>Km Mapped:</strong> {stats.get('km_mapped', 0.0)}</div></div>"
        + f"<table><thead><tr><th>Rank</th><th>Band</th><th>Priority</th><th>Photo</th><th>Location</th><th>History</th><th>Sign-off</th></tr></thead><tbody>{table_body}</tbody></table>"
        + "</body></html>"
    )


def make_handler(manager: InferenceManager):
    ui_bytes = WEB_UI_PATH.read_bytes()
    deck_bundle_path = VENDOR_BUNDLE_PATH if VENDOR_BUNDLE_PATH.is_file() else PYDECK_BUNDLE_PATH
    deck_bundle_bytes = deck_bundle_path.read_bytes() if deck_bundle_path.is_file() else b""

    class AppHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # noqa: A002
            return  # keep terminal logs clean

        def _send_json(self, payload: dict, status: int = 200, extra_headers: dict[str, str] | None = None):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, str(hv))
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, body: bytes, ctype: str, status: int = 200, extra_headers: dict[str, str] | None = None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, str(hv))
            self.end_headers()
            self.wfile.write(body)

        def _read_body_bytes(self, max_bytes: int = 16 * 1024 * 1024) -> bytes:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0 or length > max_bytes:
                return b""
            chunks = []
            remaining = length
            while remaining > 0:
                chunk = self.rfile.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            if remaining > 0:
                return b""
            return b"".join(chunks)

        @staticmethod
        def _parse_geo_filters(qs: dict[str, str]) -> dict:
            if "bands" in qs:
                bands_raw = qs.get("bands", "").strip()
                if bands_raw.upper() == "NONE" or bands_raw == "":
                    bands: set[str] | None = set()
                else:
                    bands = {b.strip().upper() for b in bands_raw.split(",") if b.strip()}
            else:
                bands = None
            try:
                min_conf = float(qs.get("min_conf", "0.0") or 0.0)
            except ValueError:
                min_conf = 0.0
            window = qs.get("window", "all") or "all"
            return {"bands": bands, "min_conf": min_conf, "window": window}

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            qs = {k: v[0] for k, v in parse_qs(parsed.query, keep_blank_values=True).items()}

            if path == "/" or path == "/index.html":
                self._send_bytes(ui_bytes, "text/html; charset=utf-8")
                return

            if path == "/mobile" or path == "/mobile.html":
                if not MOBILE_UI_PATH.is_file():
                    self.send_error(404, "mobile_ui.html missing")
                    return
                self._send_bytes(MOBILE_UI_PATH.read_bytes(), "text/html; charset=utf-8", extra_headers={"Cache-Control": "no-store"})
                return

            if path == "/api/connect-info":
                meta = manager.server_meta
                scheme = meta.get("scheme", "http")
                port = meta.get("port", 8000)
                lan_ips = get_lan_ips()
                req_host = (self.headers.get("Host") or "").split(":")[0]
                hosts = list(dict.fromkeys([*lan_ips, *( [req_host] if req_host and req_host not in {"0.0.0.0", "127.0.0.1", "localhost"} else [] )]))
                if not hosts:
                    hosts = [req_host or "127.0.0.1"]
                mobile_urls = [f"{scheme}://{h}:{port}/mobile" for h in hosts]
                desktop_urls = [f"{scheme}://{h}:{port}/" for h in hosts]
                self._send_json({
                    "scheme": scheme,
                    "https_enabled": bool(meta.get("https_enabled")),
                    "host": meta.get("host", "127.0.0.1"),
                    "port": port,
                    "lan_ips": lan_ips,
                    "mobile_urls": mobile_urls,
                    "desktop_urls": desktop_urls,
                    "primary_mobile_url": mobile_urls[0],
                    "qr_svg_url": "/api/qr.svg",
                })
                return

            if path == "/api/qr.svg":
                meta = manager.server_meta
                scheme = meta.get("scheme", "http")
                port = meta.get("port", 8000)
                lan_ips = get_lan_ips()
                default_host = lan_ips[0] if lan_ips else ((self.headers.get("Host") or "127.0.0.1").split(":")[0])
                target_url = qs.get("url") or f"{scheme}://{default_host}:{port}/mobile"
                svg_bytes = svg_qr(target_url).encode("utf-8")
                self._send_bytes(svg_bytes, "image/svg+xml; charset=utf-8", extra_headers={"Cache-Control": "no-store"})
                return

            if path == "/map" or path == "/static/map.html":
                if not MAP_HTML_PATH.is_file():
                    self.send_error(404, "map.html missing")
                    return
                self._send_bytes(MAP_HTML_PATH.read_bytes(), "text/html; charset=utf-8", extra_headers={"Cache-Control": "no-store"})
                return

            if path == "/static/hero-bg.webp":
                if not HERO_BG_PATH.is_file():
                    self.send_error(404, "Background image missing")
                    return
                self._send_bytes(HERO_BG_PATH.read_bytes(), "image/webp", extra_headers={"Cache-Control": "public, max-age=86400"})
                return

            if path.startswith("/api/source-video/"):
                key = path.split("/")[-1]
                vpath = (ROOT / "videos" / "sample_video.mp4") if key == "sample" else (ROOT / "runs" / "prototype_sim" / "sim_corridor.mp4") if key == "prototype" else None
                if vpath is None or not vpath.is_file():
                    self.send_error(404, "Source video not found")
                    return
                raw = vpath.read_bytes()
                size = len(raw)
                rng = self.headers.get("Range", "")
                if rng.startswith("bytes="):
                    part = rng.removeprefix("bytes=").split(",")[0].strip()
                    s_str, _, e_str = part.partition("-")
                    start = int(s_str) if s_str else 0
                    end = int(e_str) if e_str else size - 1
                    end = min(end, size - 1)
                    if start > end or start < 0:
                        self.send_error(416)
                        return
                    chunk = raw[start:end + 1]
                    self._send_bytes(
                        chunk,
                        "video/mp4",
                        status=206,
                        extra_headers={
                            "Accept-Ranges": "bytes",
                            "Content-Range": f"bytes {start}-{end}/{size}",
                            "Cache-Control": "no-store",
                        },
                    )
                else:
                    self._send_bytes(raw, "video/mp4", extra_headers={"Accept-Ranges": "bytes", "Cache-Control": "no-store"})
                return

            if path == "/static/vendor/deck-bundle.js":
                if not deck_bundle_bytes:
                    self.send_error(404, "pydeck static bundle unavailable")
                    return
                self._send_bytes(deck_bundle_bytes, "application/javascript; charset=utf-8", extra_headers={"Cache-Control": "public, max-age=86400"})
                return

            if path == "/api/map/state":
                try:
                    client_rev = int(qs.get("rev", "-1") or -1)
                except ValueError:
                    client_rev = -1
                current_rev = manager.geo_repo.get_rev()
                if client_rev >= 0 and client_rev == current_rev and qs.get("force") != "1":
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    return
                flt = self._parse_geo_filters(qs)
                theme = qs.get("theme", "dark") or "dark"
                density = qs.get("density", "none") or "none"
                layers_raw = qs.get("layers", "")
                enabled_layers = {x.strip() for x in layers_raw.split(",") if x.strip()} if "layers" in qs else None
                spec = build_deck_spec(
                    repo=manager.geo_repo,
                    bands=flt["bands"],
                    min_conf=flt["min_conf"],
                    window=flt["window"],
                    theme=theme,
                    density=density,
                    enabled_layers=enabled_layers,
                )
                self._send_json(spec)
                return

            if path == "/api/info":
                self._send_json({
                    "device_label": manager.device_label,
                    "severity_mode": "YOLO26n-cls" if manager.cls is not None else "Area heuristic",
                    "has_sample": (ROOT / "videos" / "sample_video.mp4").is_file(),
                    "has_proto": (ROOT / "runs" / "prototype_sim" / "sim_corridor.mp4").is_file(),
                })
                return

            if path == "/api/potholes":
                flt = self._parse_geo_filters(qs)
                self._send_json({
                    "rev": manager.geo_repo.get_rev(),
                    "stats": manager.geo_repo.get_stats(),
                    "potholes": manager.geo_repo.list_potholes(**flt),
                })
                return

            if path == "/api/potholes.geojson":
                flt = self._parse_geo_filters(qs)
                body = json.dumps(manager.geo_repo.export_geojson(**flt), indent=2).encode("utf-8")
                self._send_bytes(
                    body,
                    "application/geo+json; charset=utf-8",
                    extra_headers={"Content-Disposition": 'attachment; filename="potholes.geojson"', "Cache-Control": "no-store"},
                )
                return

            if path == "/api/potholes.csv":
                flt = self._parse_geo_filters(qs)
                body = manager.geo_repo.export_csv(**flt).encode("utf-8")
                self._send_bytes(
                    body,
                    "text/csv; charset=utf-8",
                    extra_headers={"Content-Disposition": 'attachment; filename="potholes.csv"', "Cache-Control": "no-store"},
                )
                return

            if path == "/api/work-order.html":
                flt = self._parse_geo_filters(qs)
                rows = manager.geo_repo.list_potholes(**flt)
                stats = manager.geo_repo.get_stats()
                page = _render_work_order_html(rows, stats).encode("utf-8")
                self._send_bytes(page, "text/html; charset=utf-8", extra_headers={"Cache-Control": "no-store"})
                return

            if path.startswith("/api/crop/"):
                pid = path.split("/")[-1]
                data = manager.geo_repo.get_crop_bytes(pid)
                if data is None:
                    self.send_error(404, "Crop not found")
                    return
                self._send_bytes(data, "image/jpeg", extra_headers={"Cache-Control": "no-store"})
                return

            if path == "/api/sessions":
                live_sessions = []
                for sid, sess in manager.ingest.sessions.items():
                    fx = sess.gps_filter.latest_fix
                    live_sessions.append({
                        "session_id": sid,
                        "label": sess.label,
                        "frames_processed": sess.frames_processed,
                        "dropped_frames": sess.dropped_frames,
                        "fps": round(sess.fps_ema, 1),
                        "proc_ms": sess.last_proc_ms,
                        "model_ms": sess.last_model_ms,
                        "geo_quality": fx.geo_quality if fx else "none",
                        "gps_mode": fx.gps_mode if fx else sess.config.get("gps_mode", "real"),
                    })
                self._send_json({"sessions": manager.geo_repo.list_sessions(), "live_ingest": live_sessions})
                return

            if path.startswith("/api/status/"):
                job_id = path.split("/")[-1]
                job = manager.jobs.get(job_id)
                if job is None:
                    self._send_json({"error": "Job not found"}, 404)
                    return
                with job.lock:
                    fx = job.gps_filter.latest_fix
                    payload = {
                        "job_id": job.job_id,
                        "label": job.label,
                        "out_dir": str(job.out_dir),
                        "state": job.state,
                        "error": job.error,
                        "total_frames": job.total_frames,
                        "frames_processed": job.frames_processed,
                        "fps": job.fps,
                        "model_ms": job.model_ms,
                        "filtered_oversized": job.filtered_oversized,
                        "unique_potholes": len(job.ranked),
                        "by_severity": job.by_severity,
                        "by_band": job.by_band,
                        "ranked": job.ranked,
                        "reports_ready": job.reports_ready,
                        "gps_mode": fx.gps_mode if fx else job.gps_mode,
                        "geo_quality": fx.geo_quality if fx else "none",
                        "gps_fixes": job.gps_filter.accepted_fixes,
                        "map_rev": manager.geo_repo.get_rev(),
                    }
                self._send_json(payload)
                return

            if path.startswith("/api/snapshot/"):
                sid = path.split("/")[-1].removesuffix(".jpg")
                job = manager.jobs.get(sid)
                sess = manager.ingest.sessions.get(sid) if job is None else None
                target = job if job is not None else sess
                if target is None or target.latest_jpeg is None:
                    self.send_error(404, "Snapshot not available")
                    return
                with target.lock:
                    jpg = target.latest_jpeg
                self._send_bytes(jpg, "image/jpeg", extra_headers={"Cache-Control": "no-store"})
                return

            if path.startswith("/stream/"):
                job_id = path.split("/")[-1]
                job = manager.jobs.get(job_id)
                sess = manager.ingest.sessions.get(job_id) if job is None else None
                if job is None and sess is None:
                    self.send_error(404, "Stream not found")
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                last_sent = None
                target = job if job is not None else sess
                parts_sent = 0
                try:
                    while True:
                        with target.frame_cond:
                            wait_t = 0.12 if parts_sent == 1 else 0.5
                            if job is not None:
                                while (
                                    job.latest_jpeg is last_sent
                                    and job.state == "running"
                                    and not job.stop_event.is_set()
                                ):
                                    if not job.frame_cond.wait(timeout=wait_t):
                                        break
                                jpg = job.latest_jpeg
                                done = job.state != "running" or job.stop_event.is_set()
                            else:
                                while target.latest_jpeg is last_sent:
                                    if not target.frame_cond.wait(timeout=wait_t):
                                        break
                                jpg = target.latest_jpeg
                                done = False
                        # Send new frame, or repeat frame #1 once after 120ms so Chromium displays paused/single frames immediately
                        if jpg is not None and (jpg is not last_sent or parts_sent == 1):
                            last_sent = jpg
                            part = (
                                b"--frame\r\nContent-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                                + jpg
                                + b"\r\n"
                            )
                            self.wfile.write(part)
                            self.wfile.flush()
                            parts_sent += 1
                        if done and target.latest_jpeg is last_sent:
                            self.wfile.write(b"--frame--\r\n")
                            self.wfile.flush()
                            break
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                return

            if path.startswith("/api/download/"):
                parts = path.split("/")
                if len(parts) != 5:
                    self.send_error(404)
                    return
                _, _, _, job_id, fname = parts
                if fname not in ALLOWED_DOWNLOADS:
                    self.send_error(403, "Invalid filename")
                    return
                job = manager.jobs.get(job_id)
                if job is None:
                    self.send_error(404, "Job not found")
                    return
                fpath = job.out_dir / fname
                if not fpath.is_file():
                    self.send_error(404, "File not ready")
                    return
                data = fpath.read_bytes()
                ctype = "video/mp4" if fname.endswith(".mp4") else "text/csv" if fname.endswith(".csv") else "application/json"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(404, "Not found")

        def do_POST(self):
            parsed = urlparse(self.path)
            path = parsed.path
            qs = {k: v[0] for k, v in parse_qs(parsed.query).items()}

            if path.startswith("/api/ingest/"):
                session_id = path.split("/")[-1].strip()
                if not session_id:
                    self._send_json({"error": "Missing session_id"}, 400)
                    return
                raw_jpeg = self._read_body_bytes()
                if not raw_jpeg:
                    self._send_json({"error": "Empty or oversized frame body"}, 400)
                    return
                meta = {
                    "lat": self.headers.get("X-Lat") or qs.get("lat"),
                    "lon": self.headers.get("X-Lon") or qs.get("lon"),
                    "acc": self.headers.get("X-Acc") or qs.get("acc"),
                    "heading": self.headers.get("X-Heading") or qs.get("heading"),
                    "speed": self.headers.get("X-Speed") or qs.get("speed"),
                    "ts": self.headers.get("X-Ts") or qs.get("ts"),
                    "gps_mode": self.headers.get("X-Gps-Mode") or qs.get("gps_mode"),
                    "road_class": self.headers.get("X-Road-Class") or qs.get("road_class"),
                    "preset": self.headers.get("X-Preset") or qs.get("preset"),
                    "conf": self.headers.get("X-Conf") or qs.get("conf"),
                    "iou": self.headers.get("X-Iou") or qs.get("iou"),
                    "imgsz": self.headers.get("X-Imgsz") or qs.get("imgsz"),
                    "min_frames": self.headers.get("X-Min-Frames") or qs.get("min_frames"),
                    "roi_top": self.headers.get("X-Roi-Top") or qs.get("roi_top"),
                    "camera_height_m": self.headers.get("X-Camera-Height") or qs.get("camera_height_m"),
                    "camera_pitch_deg": self.headers.get("X-Camera-Pitch") or qs.get("camera_pitch_deg"),
                    "hfov_deg": self.headers.get("X-Hfov") or qs.get("hfov_deg"),
                    "merge_radius_m": self.headers.get("X-Merge-Radius") or qs.get("merge_radius_m"),
                    "label": self.headers.get("X-Label") or qs.get("label"),
                    "privacy_blur": (self.headers.get("X-Privacy-Blur") or qs.get("privacy_blur") or "").lower() in {"1", "true", "yes"},
                }
                res = manager.ingest.submit_frame(session_id, raw_jpeg, meta)
                headers = {
                    "X-Proc-Ms": str(res.get("proc_ms", 0.0)),
                    "X-Dropped": "1" if res.get("dropped") else "0",
                }
                self._send_json(res, status=200, extra_headers=headers)
                return

            if path.startswith("/api/session/") and path.endswith("/gps"):
                parts = [p for p in path.split("/") if p]
                if len(parts) != 4:
                    self._send_json({"error": "Invalid path"}, 400)
                    return
                session_id = parts[2]
                raw = self._read_body_bytes(max_bytes=256 * 1024)
                try:
                    data = json.loads(raw.decode("utf-8")) if raw else {}
                except json.JSONDecodeError:
                    self._send_json({"error": "Invalid JSON body"}, 400)
                    return
                gps_mode = str(data.get("gps_mode") or "real")
                if gps_mode not in {"real", "simulated"}:
                    gps_mode = "real"
                job = manager.jobs.get(session_id)
                if job is not None:
                    with job.lock:
                        fix = job.gps_filter.update(
                            data.get("lat"),
                            data.get("lon"),
                            acc_m=data.get("acc"),
                            heading_deg=data.get("heading"),
                            speed_mps=data.get("speed"),
                            ts=data.get("ts"),
                            gps_mode=gps_mode,
                        )
                        job.gps_mode = gps_mode
                    if fix is None:
                        self._send_json({"accepted": False})
                        return
                    rev = manager.geo_repo.record_vehicle_point(
                        session_id, fix.lat, fix.lon, fix.acc_m, fix.heading_deg, fix.speed_mps, fix.ts, fix.gps_mode
                    )
                    manager.geo_repo.update_session_progress(session_id, distance_m=job.gps_filter.total_distance_m, gps_mode=gps_mode)
                    self._send_json({"accepted": True, "lat": fix.lat, "lon": fix.lon, "geo_quality": fix.geo_quality, "gps_mode": fix.gps_mode, "rev": rev})
                    return

                out = manager.ingest.push_gps(
                    session_id,
                    data.get("lat"),
                    data.get("lon"),
                    acc_m=data.get("acc"),
                    heading_deg=data.get("heading"),
                    speed_mps=data.get("speed"),
                    ts=data.get("ts"),
                    gps_mode=gps_mode,
                )
                self._send_json(out)
                return

            if path == "/api/route-upload":
                raw = self._read_body_bytes(max_bytes=4 * 1024 * 1024)
                if not raw:
                    self._send_json({"error": "Empty route body"}, 400)
                    return
                txt = raw.decode("utf-8", errors="ignore")
                gps_mode_arg = qs.get("gps_mode", "real")
                pts = []
                if txt.lstrip().startswith("{"):
                    try:
                        obj = json.loads(txt)
                        pts = [(float(p[0]), float(p[1]), None) for p in obj.get("points", [])]
                        gps_mode_arg = obj.get("gps_mode", gps_mode_arg)
                    except Exception:  # noqa: BLE001
                        pts = []
                elif "<gpx" in txt.lower():
                    try:
                        pts = parse_gpx_points(txt)
                    except Exception:  # noqa: BLE001
                        pts = []
                else:
                    pts = parse_route_csv(txt)
                if not pts:
                    self._send_json({"error": "No valid lat,lon coordinates found in route file"}, 400)
                    return
                rid = uuid.uuid4().hex[:10]
                if gps_mode_arg not in {"real", "simulated"}:
                    gps_mode_arg = "real"
                manager.staged_routes[rid] = {"points": pts, "gps_mode": gps_mode_arg}
                self._send_json({"route_id": rid, "points_count": len(pts), "gps_mode": gps_mode_arg})
                return

            if path == "/api/upload":
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    self._send_json({"error": "Empty upload body"}, 400)
                    return
                raw_name = Path(qs.get("filename", "uploaded_video.mp4")).name
                suffix = Path(raw_name).suffix.lower() or ".mp4"
                if suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
                    self._send_json({"error": f"Unsupported video format: {suffix}"}, 400)
                    return

                upload_dir = manager.out_root / "_uploads"
                upload_dir.mkdir(parents=True, exist_ok=True)
                dest = upload_dir / f"{uuid.uuid4().hex[:8]}{suffix}"
                remaining = length
                with open(dest, "wb") as f:
                    while remaining > 0:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        f.write(chunk)
                        remaining -= len(chunk)
                if remaining > 0:
                    dest.unlink(missing_ok=True)
                    self._send_json({"error": "Incomplete upload"}, 400)
                    return

                job = manager.start_job(str(dest), raw_name, qs)
                self._send_json({"job_id": job.job_id})
                return

            if path == "/api/start":
                src_key = qs.get("source", "")
                params = dict(qs)
                body_raw = self._read_body_bytes(max_bytes=2 * 1024 * 1024)
                if body_raw:
                    try:
                        extra = json.loads(body_raw.decode("utf-8"))
                        if isinstance(extra, dict):
                            params.update(extra)
                    except json.JSONDecodeError:
                        pass
                if src_key == "sample":
                    src = ROOT / "videos" / "sample_video.mp4"
                    if not src.is_file():
                        self._send_json({"error": "videos/sample_video.mp4 not found"}, 404)
                        return
                    job = manager.start_job(str(src), "sample_video.mp4", params)
                elif src_key == "prototype":
                    src = ROOT / "runs" / "prototype_sim" / "sim_corridor.mp4"
                    if not src.is_file():
                        self._send_json({"error": "Run validate_prototype.py first"}, 404)
                        return
                    proto_gps = ROOT / "runs" / "prototype_sim" / "sim_gps.csv"
                    if "gps_csv" not in params and "route_points" not in params and proto_gps.is_file():
                        params["gps_csv"] = str(proto_gps)
                        params.setdefault("gps_mode", "simulated")
                    job = manager.start_job(str(src), "sim_corridor.mp4", params)
                elif src_key == "webcam":
                    job = manager.start_job(0, "Live Webcam #0", params)
                else:
                    self._send_json({"error": f"Unknown preset source: {src_key}"}, 400)
                    return
                self._send_json({"job_id": job.job_id})
                return

            if path.startswith("/api/stop/"):
                job_id = path.split("/")[-1]
                ok = manager.stop_job(job_id)
                self._send_json({"stopped": ok}, 200 if ok else 404)
                return

            self._send_json({"error": "Unknown POST endpoint"}, 404)

        def do_DELETE(self):
            parsed = urlparse(self.path)
            path = parsed.path
            qs = {k: v[0] for k, v in parse_qs(parsed.query).items()}
            if path == "/api/potholes":
                confirmed = qs.get("confirm", "").lower() in {"1", "true", "yes"}
                if not confirmed:
                    raw = self._read_body_bytes(max_bytes=64 * 1024)
                    if raw:
                        try:
                            confirmed = bool(json.loads(raw.decode("utf-8")).get("confirm"))
                        except json.JSONDecodeError:
                            confirmed = False
                if not confirmed:
                    self._send_json({"error": "Reset requires confirm=true"}, 400)
                    return
                rev = manager.geo_repo.reset_all(confirm=True)
                self._send_json({"cleared": True, "rev": rev})
                return
            self._send_json({"error": "Unknown DELETE endpoint"}, 404)

    return AppHandler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (ssl.SSLError, ConnectionResetError, BrokenPipeError, ConnectionAbortedError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def build_server(
    host: str,
    port: int,
    seg_model,
    cls_model,
    device,
    half: bool,
    device_label: str,
    out_root: Path | None = None,
    geo_repo: GeoRepository | None = None,
    https_enabled: bool = False,
    poly_model=None,
):
    manager = InferenceManager(seg_model, cls_model, device, half, device_label, out_root=out_root, geo_repo=geo_repo, poly_model=poly_model)
    server = ReusableThreadingHTTPServer((host, port), make_handler(manager))
    actual_port = server.server_address[1]
    manager.server_meta = {
        "scheme": "https" if https_enabled else "http",
        "host": host,
        "port": actual_port,
        "https_enabled": bool(https_enabled),
    }
    return server, manager


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--https", action="store_true", help="serve auto-generated self-signed HTTPS for phone cameras on LAN")
    ap.add_argument("--cert", default=None, help="optional TLS certificate PEM path")
    ap.add_argument("--key", default=None, help="optional TLS private key PEM path")
    ap.add_argument("--weights", default=str(ROOT / "weights" / "pothole_seg_best.pt"))
    ap.add_argument("--poly-weights", default=str(DEFAULT_POLY_WEIGHTS))
    ap.add_argument("--severity-weights", default=str(ROOT / "weights" / "severity_best.pt"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--no-half", action="store_true")
    ap.add_argument("--open", action="store_true", help="open browser automatically")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    if not Path(args.weights).exists():
        raise SystemExit(f"Weights not found: {args.weights}")
    cuda = torch.cuda.is_available() and str(args.device) != "cpu"
    device = device_arg(args.device) if cuda else "cpu"
    half = cuda and not args.no_half and not str(args.weights).endswith((".onnx", ".engine"))
    device_label = torch.cuda.get_device_name(0) if cuda else "CPU"

    print("Loading YOLO26 models...")
    seg = YOLO(args.weights)
    poly_seg = YOLO(args.poly_weights) if (args.poly_weights and Path(args.poly_weights).exists()) else None
    cls = YOLO(args.severity_weights) if Path(args.severity_weights).exists() else None

    server, manager = build_server(args.host, args.port, seg, cls, device, half, device_label, https_enabled=args.https, poly_model=poly_seg)
    manager.warmup()
    if args.https:
        if args.cert and args.key:
            cert_path, key_path = Path(args.cert), Path(args.key)
        else:
            cert_path, key_path = ensure_self_signed_cert()
        wrap_server_ssl(server, cert_path, key_path)
        print(f"HTTPS enabled using SAN certificate: {cert_path}")

    scheme = "https" if args.https else "http"
    open_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    local_url = f"{scheme}://{open_host}:{args.port}/"
    lan_ips = get_lan_ips()
    primary_ip = lan_ips[0] if lan_ips else open_host
    mobile_url = f"{scheme}://{primary_ip}:{args.port}/mobile"

    print(f"Studio ready at {local_url} ({device_label})")
    for ip in lan_ips:
        print(f"LAN Phone Camera URL: {scheme}://{ip}:{args.port}/mobile")
    if args.host == "127.0.0.1":
        print("Tip: pass --host 0.0.0.0 --https to accept phone connections over Wi-Fi.")
    elif args.https:
        print("First visit on phone will show a self-signed cert warning -> tap Advanced / Proceed.")
    try:
        print(f"\nScan QR on phone -> {mobile_url}\n{ascii_qr(mobile_url)}\n")
    except Exception:  # noqa: BLE001
        pass

    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(local_url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        manager.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
