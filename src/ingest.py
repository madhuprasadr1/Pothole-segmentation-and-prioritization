"""Live camera frame ingestion worker with per-session one-slot queues and tracker isolation."""
from __future__ import annotations

import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from geo_db import DEFAULT_MERGE_RADIUS_M, GeoRepository, TrackReport
from geo_ref import (
    DEFAULT_CAMERA_HEIGHT_M,
    DEFAULT_CAMERA_PITCH_DEG,
    DEFAULT_HFOV_DEG,
    GpsFilter,
)
from infer_video import DEFAULT_TRACKER, PotholeSystem, Track, draw_hud
from priority import ROAD_EXPOSURE, band, priority_score
from utils import SEV_NAMES


DEFAULT_PRESETS = {
    "dashcam": {"roi_top": 0.15, "roi_bottom": 1.0, "max_area_ratio": 0.50},
    "close": {"roi_top": 0.0, "roi_bottom": 1.0, "max_area_ratio": 0.65},
}


def swap_in_tracker_state(seg_model, tracker_state: list, track_id_cursor: int) -> None:
    """Restore a session's Ultralytics ByteTrack state & BaseTrack ID counter before seg.track."""
    predictor = getattr(seg_model, "predictor", None)
    if predictor is not None:
        predictor.trackers = list(tracker_state) if tracker_state else []
    try:
        from ultralytics.trackers.basetrack import BaseTrack

        BaseTrack._count = int(track_id_cursor)
    except Exception:  # noqa: BLE001
        pass


def swap_out_tracker_state(seg_model) -> tuple[list, int]:
    """Capture the active Ultralytics ByteTrack state & BaseTrack ID counter after seg.track."""
    predictor = getattr(seg_model, "predictor", None)
    trackers = list(getattr(predictor, "trackers", []) or []) if predictor is not None else []
    cursor = 0
    try:
        from ultralytics.trackers.basetrack import BaseTrack

        cursor = int(getattr(BaseTrack, "_count", 0))
    except Exception:  # noqa: BLE001
        pass
    return trackers, cursor


def sync_system_tracks_to_repo(
    system: PotholeSystem,
    repo: GeoRepository,
    session_id: str,
    gps_filter: GpsFilter,
    committed_sigs: dict[int, tuple[int, int]],
    camera_height_m: float = DEFAULT_CAMERA_HEIGHT_M,
    camera_pitch_deg: float = DEFAULT_CAMERA_PITCH_DEG,
    hfov_deg: float = DEFAULT_HFOV_DEG,
    merge_radius_m: float = 5.0,
    privacy_blur: bool = False,
    now_wall: float | None = None,
) -> tuple[int, int]:
    """Upsert newly confirmed tracks & refine changed active tracks in GeoRepository.

    Uses deterministic `report_id = f"{session_id}:{tid}"` so one ByteTrack track
    counts as strictly one observation report even under live progressive updates.
    Returns (upserted_count, merged_count).
    """
    upserted = 0
    merged = 0
    now = time.time() if now_wall is None else float(now_wall)

    for tr in system.confirmed():
        lvl = system.level_of(tr)
        sig = (lvl, round(tr.max_area, 4))
        already = tr.tid in committed_sigs
        if already and committed_sigs[tr.tid] == sig:
            continue

        bottom_xy = tr.best_bottom_xy or (system.W / 2.0, system.H * 0.78)
        votes = {SEV_NAMES[k]: int(tr.votes.get(k, 0)) for k in range(3)}
        if sum(votes.values()) == 0:
            votes[SEV_NAMES[lvl]] = 1

        proj = gps_filter.project_detection(
            y_bottom_px=float(bottom_xy[1]),
            frame_w=system.W,
            frame_h=system.H,
            camera_height_m=camera_height_m,
            camera_pitch_deg=camera_pitch_deg,
            hfov_deg=hfov_deg,
            ts=None,
        )

        if proj is not None:
            lat, lon, acc_m, hdg, geo_quality, gps_mode, _dist_m = proj
        elif tr.lat is not None and tr.lon is not None:
            lat, lon, acc_m, hdg, geo_quality, gps_mode = float(tr.lat), float(tr.lon), 10.0, None, "low", "real"
        else:
            # Skip GeoDB commit until a valid GPS fix (<30 m accuracy) exists for this track
            continue

        tr.lat, tr.lon = lat, lon
        report = TrackReport(
            report_id=f"{session_id}:{tr.tid}",
            session_id=session_id,
            track_id=tr.tid,
            lat=lat,
            lon=lon,
            acc_m=acc_m,
            heading_deg=hdg,
            severity_votes=votes,
            max_area_ratio=float(tr.max_area),
            mean_conf=float(tr.conf_sum / max(tr.n, 1)),
            frames_seen=int(tr.n),
            exposure=float(system.exposure),
            observed_at=now,
            geo_quality=geo_quality,
            gps_mode=gps_mode,
            crop_bgr=tr.best_crop,
            merge_radius_m=float(merge_radius_m),
            privacy_blur=bool(privacy_blur),
        )
        res = repo.upsert_track_report(report, refine_existing=already)
        committed_sigs[tr.tid] = sig
        if not already:
            upserted += 1
            if res.get("merged"):
                merged += 1

    return upserted, merged


@dataclass
class IngestPacket:
    jpeg_bytes: bytes
    meta: dict
    received_at: float
    done_event: threading.Event = field(default_factory=threading.Event)
    dropped: bool = False
    result: dict = field(default_factory=dict)


@dataclass
class LiveSession:
    session_id: str
    label: str
    gps_filter: GpsFilter = field(default_factory=GpsFilter)
    system: PotholeSystem | None = None
    frame_wh: tuple[int, int] | None = None
    tracker_state: list = field(default_factory=list)
    track_id_cursor: int = 0
    committed_sigs: dict[int, tuple] = field(default_factory=dict)
    frames_processed: int = 0
    dropped_frames: int = 0
    fps_ema: float = 0.0
    last_proc_ms: float = 0.0
    last_model_ms: float = 0.0
    last_frame_at: float = 0.0
    latest_jpeg: bytes | None = None
    frame_cond: threading.Condition = field(default_factory=threading.Condition)
    lock: threading.Lock = field(default_factory=threading.Lock)
    pending_packet: IngestPacket | None = None
    config: dict = field(default_factory=dict)


class LiveIngestManager:
    """Single-GPU-worker frame ingest queue supporting concurrent isolated camera sessions."""

    def __init__(self, seg_model, cls_model, device, half: bool, repo: GeoRepository, gpu_lock: threading.Lock, poly_model=None):
        self.seg = seg_model
        self.poly_seg = poly_model
        self.cls = cls_model
        self.device = device
        self.half = half
        self.repo = repo
        self.gpu_lock = gpu_lock

        self.sessions: dict[str, LiveSession] = {}
        self._queue_lock = threading.Lock()
        self._worker_cond = threading.Condition(self._queue_lock)
        self._ready_queue: deque[str] = deque()
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._worker_loop, name="LiveIngestGPU", daemon=True)
        self._worker.start()

    def shutdown(self, timeout: float = 4.0) -> None:
        self._stop_event.set()
        with self._queue_lock:
            for s in self.sessions.values():
                if s.pending_packet is not None:
                    pkt = s.pending_packet
                    s.pending_packet = None
                    pkt.dropped = True
                    pkt.result = {"dropped": True, "proc_ms": 0.0}
                    pkt.done_event.set()
                with s.frame_cond:
                    s.frame_cond.notify_all()
            self._worker_cond.notify_all()
        if self._worker.is_alive():
            self._worker.join(timeout=timeout)

    def get_or_create_session(self, session_id: str, meta: dict | None = None) -> LiveSession:
        with self._queue_lock:
            sess = self.sessions.get(session_id)
            if sess is None:
                m = meta or {}
                label = str(m.get("label") or f"Phone {session_id[:6]}")
                road_class = str(m.get("road_class") or "arterial")
                if road_class not in ROAD_EXPOSURE:
                    road_class = "arterial"
                gps_mode = str(m.get("gps_mode") or "real")
                if gps_mode not in {"real", "simulated"}:
                    gps_mode = "real"
                sess = LiveSession(session_id=session_id, label=label, config=dict(m))
                self.sessions[session_id] = sess
                self.repo.start_session(
                    session_id=session_id,
                    source_type="phone",
                    label=label,
                    gps_mode=gps_mode,
                    road_class=road_class,
                    exposure=ROAD_EXPOSURE[road_class],
                )
            elif meta:
                sess.config.update({k: v for k, v in meta.items() if v is not None})
            return sess

    def push_gps(self, session_id: str, lat, lon, acc_m=None, heading_deg=None, speed_mps=None, ts=None, gps_mode="real") -> dict:
        sess = self.get_or_create_session(session_id, {"gps_mode": gps_mode})
        fix = sess.gps_filter.update(lat, lon, acc_m=acc_m, heading_deg=heading_deg, speed_mps=speed_mps, ts=ts, gps_mode=gps_mode)
        if fix is None:
            return {"accepted": False, "rejected_poor_accuracy": sess.gps_filter.rejected_poor_accuracy}
        rev = self.repo.record_vehicle_point(
            session_id=session_id,
            lat=fix.lat,
            lon=fix.lon,
            acc_m=fix.acc_m,
            heading_deg=fix.heading_deg,
            speed_mps=fix.speed_mps,
            ts=fix.ts,
            gps_mode=fix.gps_mode,
        )
        self.repo.update_session_progress(session_id, distance_m=sess.gps_filter.total_distance_m, gps_mode=fix.gps_mode)
        return {
            "accepted": True,
            "lat": fix.lat,
            "lon": fix.lon,
            "acc_m": fix.acc_m,
            "heading_deg": fix.heading_deg,
            "geo_quality": fix.geo_quality,
            "gps_mode": fix.gps_mode,
            "rev": rev,
        }

    def submit_frame(self, session_id: str, jpeg_bytes: bytes, meta: dict) -> dict:
        """Queue latest frame in session's 1-slot buffer (evicting any unpicked stale frame)."""
        sess = self.get_or_create_session(session_id, meta)
        pkt = IngestPacket(jpeg_bytes=jpeg_bytes, meta=meta, received_at=time.perf_counter())
        with self._queue_lock:
            if sess.pending_packet is not None:
                stale = sess.pending_packet
                stale.dropped = True
                stale.result = {
                    "session_id": session_id,
                    "dropped": True,
                    "proc_ms": 0.0,
                    "dropped_frames": sess.dropped_frames + 1,
                }
                stale.done_event.set()
                sess.dropped_frames += 1
            sess.pending_packet = pkt
            if session_id not in self._ready_queue:
                self._ready_queue.append(session_id)
            self._worker_cond.notify()

        pkt.done_event.wait(timeout=15.0)
        if not pkt.done_event.is_set():
            return {"session_id": session_id, "dropped": True, "proc_ms": 0.0, "error": "Worker timeout"}
        return pkt.result

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            pkt = None
            sess = None
            with self._queue_lock:
                while not self._ready_queue and not self._stop_event.is_set():
                    self._worker_cond.wait(timeout=0.5)
                if self._stop_event.is_set():
                    break
                sid = self._ready_queue.popleft()
                sess = self.sessions.get(sid)
                if sess is not None and sess.pending_packet is not None:
                    pkt = sess.pending_packet
                    sess.pending_packet = None
            if sess is None or pkt is None:
                continue
            try:
                res = self._process_packet(sess, pkt)
            except Exception as exc:  # noqa: BLE001
                res = {"session_id": sess.session_id, "dropped": False, "error": str(exc), "proc_ms": 0.0}
            pkt.result = res
            pkt.done_event.set()

    def _build_session_system(self, sess: LiveSession, w: int, h: int, meta: dict) -> PotholeSystem:
        preset_name = str(meta.get("preset") or sess.config.get("preset") or "dashcam")
        preset = DEFAULT_PRESETS.get(preset_name, DEFAULT_PRESETS["dashcam"])
        road_class = str(meta.get("road_class") or sess.config.get("road_class") or "arterial")
        if road_class not in ROAD_EXPOSURE:
            road_class = "arterial"
        conf = max(0.05, min(0.95, float(meta.get("conf") or sess.config.get("conf") or 0.18)))
        iou = max(0.25, min(0.85, float(meta.get("iou") or sess.config.get("iou") or 0.55)))
        imgsz = max(320, min(1280, int(float(meta.get("imgsz") or sess.config.get("imgsz") or 960))))
        roi_top = float(meta.get("roi_top") if meta.get("roi_top") is not None else preset["roi_top"])
        roi_bottom = float(meta.get("roi_bottom") if meta.get("roi_bottom") is not None else preset["roi_bottom"])
        max_area = float(meta.get("max_area_ratio") if meta.get("max_area_ratio") is not None else preset["max_area_ratio"])
        min_frames = max(1, int(float(meta.get("min_frames") or sess.config.get("min_frames") or 2)))
        tracker_cfg = str(meta.get("tracker") or sess.config.get("tracker") or DEFAULT_TRACKER)
        hybrid_raw = meta.get("hybrid") if meta.get("hybrid") is not None else sess.config.get("hybrid")
        hybrid = (self.poly_seg is not None) if hybrid_raw is None else (str(hybrid_raw).lower() in {"1", "true", "yes"})
        tile_raw = meta.get("horizon_tile") if meta.get("horizon_tile") is not None else sess.config.get("horizon_tile")
        horizon_tile = False if tile_raw is None else (str(tile_raw).lower() in {"1", "true", "yes"})
        model_mode = str(meta.get("model_mode") or sess.config.get("model_mode") or "combined")

        args = SimpleNamespace(
            source=f"ingest:{sess.session_id}",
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
            cls_every=6,
            roi_top=roi_top,
            roi_bottom=roi_bottom,
            max_area_ratio=max_area,
            min_area_ratio=0.0001,
            area_thresholds=[0.08, 0.20],
            road_class=road_class,
            exposure=None,
            gps_csv=None,
        )
        return PotholeSystem(self.seg, self.cls, args, (w, h), 8.0, half=self.half, device=self.device, poly_model=self.poly_seg)

    def _process_packet(self, sess: LiveSession, pkt: IngestPacket) -> dict:
        t_begin = time.perf_counter()
        arr = np.frombuffer(pkt.jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"session_id": sess.session_id, "dropped": False, "error": "Invalid JPEG frame", "proc_ms": 0.0}

        h, w = frame.shape[:2]
        meta = pkt.meta

        # Update session GPS if coordinates attached
        gps_mode = str(meta.get("gps_mode") or sess.config.get("gps_mode") or "real")
        if gps_mode not in {"real", "simulated"}:
            gps_mode = "real"
        ts_val = meta.get("ts")
        if ts_val is not None:
            try:
                ts_f = float(ts_val)
                if ts_f > 1e11:
                    ts_f /= 1000.0
            except (TypeError, ValueError):
                ts_f = time.time()
        else:
            ts_f = time.time()

        fix = None
        if meta.get("lat") is not None and meta.get("lon") is not None:
            fix = sess.gps_filter.update(
                lat=meta.get("lat"),
                lon=meta.get("lon"),
                acc_m=meta.get("acc"),
                heading_deg=meta.get("heading"),
                speed_mps=meta.get("speed"),
                ts=ts_f,
                gps_mode=gps_mode,
            )
            if fix is not None:
                self.repo.record_vehicle_point(
                    session_id=sess.session_id,
                    lat=fix.lat,
                    lon=fix.lon,
                    acc_m=fix.acc_m,
                    heading_deg=fix.heading_deg,
                    speed_mps=fix.speed_mps,
                    ts=fix.ts,
                    gps_mode=fix.gps_mode,
                )

        if sess.system is None or sess.frame_wh != (w, h):
            sess.system = self._build_session_system(sess, w, h, meta)
            sess.frame_wh = (w, h)
            sess.tracker_state = []
            sess.track_id_cursor = 0

        cam_h = float(meta.get("camera_height_m") or sess.config.get("camera_height_m") or DEFAULT_CAMERA_HEIGHT_M)
        cam_pitch = float(meta.get("camera_pitch_deg") or sess.config.get("camera_pitch_deg") or DEFAULT_CAMERA_PITCH_DEG)
        hfov = float(meta.get("hfov_deg") or sess.config.get("hfov_deg") or DEFAULT_HFOV_DEG)
        merge_r = float(meta.get("merge_radius_m") or sess.config.get("merge_radius_m") or DEFAULT_MERGE_RADIUS_M)
        privacy_blur = bool(meta.get("privacy_blur") or sess.config.get("privacy_blur") or False)

        # Single-worker GPU execution with per-session tracker state isolation
        with self.gpu_lock:
            swap_in_tracker_state(self.seg, sess.tracker_state, sess.track_id_cursor)
            t_s = sess.frames_processed * 0.15 if sess.last_frame_at == 0.0 else (time.time() - sess.last_frame_at + sess.frames_processed * 0.15)
            out = sess.system.step(frame, sess.frames_processed, float(ts_f))
            sess.tracker_state, sess.track_id_cursor = swap_out_tracker_state(self.seg)

        now_wall = time.time()
        if sess.last_frame_at > 0.0:
            inst_fps = 1.0 / max(now_wall - sess.last_frame_at, 1e-3)
            sess.fps_ema = inst_fps if sess.fps_ema == 0.0 else 0.8 * sess.fps_ema + 0.2 * inst_fps
        sess.last_frame_at = now_wall
        sess.frames_processed += 1

        upserted, merged = sync_system_tracks_to_repo(
            system=sess.system,
            repo=self.repo,
            session_id=sess.session_id,
            gps_filter=sess.gps_filter,
            committed_sigs=sess.committed_sigs,
            camera_height_m=cam_h,
            camera_pitch_deg=cam_pitch,
            hfov_deg=hfov,
            merge_radius_m=merge_r,
            privacy_blur=privacy_blur,
            now_wall=now_wall,
        )
        self.repo.update_session_progress(
            sess.session_id,
            frames_processed=sess.frames_processed,
            distance_m=sess.gps_filter.total_distance_m,
            gps_mode=gps_mode,
        )

        draw_hud(out, sess.fps_ema, sess.system)
        ok_jpg, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 75])
        with sess.lock:
            if ok_jpg:
                sess.latest_jpeg = buf.tobytes()
        with sess.frame_cond:
            sess.frame_cond.notify_all()

        proc_ms = round((time.perf_counter() - t_begin) * 1000.0, 1)
        sess.last_proc_ms = proc_ms
        sess.last_model_ms = round(sess.system.model_ms, 1)
        latest_fix = sess.gps_filter.latest_fix
        return {
            "session_id": sess.session_id,
            "dropped": False,
            "proc_ms": proc_ms,
            "model_ms": round(sess.system.model_ms, 1),
            "fps": round(sess.fps_ema, 1),
            "frame_idx": sess.frames_processed,
            "detections_in_frame": len(sess.system.last_step_detections),
            "confirmed_tracks": len(sess.system.confirmed()),
            "potholes_upserted": upserted,
            "merged_count": merged,
            "dropped_frames": sess.dropped_frames,
            "gps_accepted": fix is not None or latest_fix is not None,
            "rejected_poor_accuracy": sess.gps_filter.rejected_poor_accuracy,
            "geo_quality": latest_fix.geo_quality if latest_fix else "none",
            "gps_mode": latest_fix.gps_mode if latest_fix else gps_mode,
            "map_rev": self.repo.get_rev(),
        }
