"""Persistent, spatially indexed SQLite GeoDatabase for deduplicated potholes.

Designed behind a thin GeoRepository interface so PostgreSQL / PostGIS can replace
SQLite in multi-region municipal deployments without changing callers.
"""
from __future__ import annotations

import csv
import io
import json
import math
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from geo_ref import haversine_m
from priority import band as priority_band, priority_score
from utils import ROOT, SEV_LEVEL, SEV_NAMES

DEFAULT_DB_PATH = ROOT / "data" / "geo" / "potholes.sqlite"
DEFAULT_CROPS_DIR = ROOT / "data" / "geo" / "crops"
CELL_DEG_LAT = 0.0001  # ~11.13 m
CELL_DEG_LON = 0.0001
DEFAULT_MERGE_RADIUS_M = 5.0
MAX_CROP_BYTES = 14_500


def _grid_cell(lat: float, lon: float) -> tuple[int, int]:
    return math.floor(lat / CELL_DEG_LAT), math.floor(lon / CELL_DEG_LON)


def effective_merge_radius_m(base_radius_m: float, acc1_m: float, acc2_m: float) -> float:
    """Widen merge radius slightly when both GPS fixes have poor accuracy (>12 m), bounded <=15 m."""
    base = max(0.5, float(base_radius_m))
    if acc1_m > 12.0 and acc2_m > 12.0:
        excess = (min(float(acc1_m), 30.0) + min(float(acc2_m), 30.0)) - 24.0
        return min(15.0, max(base, base + 0.35 * excess))
    return base


def _acc_weight(acc_m: float) -> float:
    return 1.0 / (max(float(acc_m), 2.0) ** 2)


def _vote_severity(votes: dict[str, int]) -> str:
    """Pick majority severity vote, breaking exact ties toward higher hazard."""
    best_name = "low"
    best_tuple = (-1, -1)
    for name in SEV_NAMES:
        cnt = int(votes.get(name, 0))
        cand = (cnt, SEV_LEVEL[name])
        if cand > best_tuple:
            best_tuple = cand
            best_name = name
    return best_name


def encode_small_crop_jpeg(
    crop_bgr: np.ndarray,
    max_dim: int = 240,
    max_bytes: int = MAX_CROP_BYTES,
    privacy_blur: bool = False,
) -> bytes:
    """Resize and compress a pothole crop to a compact (~8-14 KB) JPEG."""
    if crop_bgr is None or crop_bgr.size == 0:
        return b""
    h, w = crop_bgr.shape[:2]
    scale = min(1.0, float(max_dim) / max(h, w, 1))
    if scale < 1.0:
        resized = cv2.resize(crop_bgr, (max(16, int(round(w * scale))), max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    else:
        resized = crop_bgr.copy()

    if privacy_blur:
        # Lightweight optional blur for top edge (where distant faces/plates might intrude)
        rh, rw = resized.shape[:2]
        band_h = max(4, int(rh * 0.14))
        resized[:band_h, :] = cv2.GaussianBlur(resized[:band_h, :], (15, 15), 0)

    for q in (78, 68, 56, 44, 34):
        ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, q])
        if not ok:
            return b""
        raw = buf.tobytes()
        if len(raw) <= max_bytes:
            return raw
    return raw


@dataclass
class TrackReport:
    report_id: str
    session_id: str
    track_id: int
    lat: float
    lon: float
    acc_m: float
    heading_deg: float | None
    severity_votes: dict[str, int]
    max_area_ratio: float
    mean_conf: float
    frames_seen: int
    exposure: float
    observed_at: float
    geo_quality: str
    gps_mode: str = "real"
    crop_bgr: np.ndarray | None = None
    crop_jpeg: bytes | None = None
    merge_radius_m: float = DEFAULT_MERGE_RADIUS_M
    privacy_blur: bool = False


class GeoRepository:
    """Thread-safe SQLite repository with spatial grid lookup and cross-session deduplication."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        crops_dir: Path | str | None = None,
    ):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.crops_dir = Path(crops_dir) if crops_dir else (self.db_path.parent / "crops" if db_path else DEFAULT_CROPS_DIR)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=15.0)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            c = self._conn
            c.execute("PRAGMA journal_mode=WAL;")
            c.execute("PRAGMA synchronous=NORMAL;")
            c.execute("PRAGMA temp_store=MEMORY;")
            c.execute("PRAGMA busy_timeout=5000;")
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                INSERT OR IGNORE INTO meta(key, value) VALUES('rev', '1');

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    source_type TEXT NOT NULL,
                    label TEXT NOT NULL,
                    gps_mode TEXT NOT NULL DEFAULT 'real',
                    road_class TEXT NOT NULL DEFAULT 'arterial',
                    exposure REAL NOT NULL DEFAULT 0.8,
                    started_at REAL NOT NULL,
                    ended_at REAL,
                    frames_processed INTEGER NOT NULL DEFAULT 0,
                    distance_m REAL NOT NULL DEFAULT 0.0,
                    track_count INTEGER NOT NULL DEFAULT 0,
                    merged_count INTEGER NOT NULL DEFAULT 0,
                    meta_json TEXT DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS potholes (
                    id TEXT PRIMARY KEY,
                    cell_lat INTEGER NOT NULL,
                    cell_lon INTEGER NOT NULL,
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    weight_sum REAL NOT NULL,
                    acc_m REAL NOT NULL,
                    severity TEXT NOT NULL,
                    severity_votes_json TEXT NOT NULL,
                    score REAL NOT NULL,
                    band TEXT NOT NULL,
                    obs_count INTEGER NOT NULL,
                    frames_seen_total INTEGER NOT NULL DEFAULT 0,
                    first_seen REAL NOT NULL,
                    last_seen REAL NOT NULL,
                    max_area_ratio REAL NOT NULL,
                    mean_conf REAL NOT NULL,
                    conf_weight_sum REAL NOT NULL,
                    exposure REAL NOT NULL DEFAULT 0.8,
                    geo_quality TEXT NOT NULL,
                    gps_mode TEXT NOT NULL DEFAULT 'real',
                    best_crop_path TEXT DEFAULT '',
                    best_crop_score REAL NOT NULL DEFAULT 0.0,
                    source_session_ids TEXT NOT NULL,
                    dedup_merges INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_potholes_cell ON potholes(cell_lat, cell_lon);
                CREATE INDEX IF NOT EXISTS idx_potholes_score ON potholes(score DESC);
                CREATE INDEX IF NOT EXISTS idx_potholes_last_seen ON potholes(last_seen DESC);

                CREATE TABLE IF NOT EXISTS observations (
                    report_id TEXT PRIMARY KEY,
                    pothole_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    acc_m REAL NOT NULL,
                    heading_deg REAL,
                    severity TEXT NOT NULL,
                    severity_votes_json TEXT NOT NULL,
                    max_area_ratio REAL NOT NULL,
                    mean_conf REAL NOT NULL,
                    frames_seen INTEGER NOT NULL,
                    exposure REAL NOT NULL,
                    geo_quality TEXT NOT NULL,
                    gps_mode TEXT NOT NULL,
                    observed_at REAL NOT NULL,
                    merged INTEGER NOT NULL DEFAULT 0,
                    crop_score REAL NOT NULL DEFAULT 0.0
                );
                CREATE INDEX IF NOT EXISTS idx_obs_pothole ON observations(pothole_id);
                CREATE INDEX IF NOT EXISTS idx_obs_session ON observations(session_id);

                CREATE TABLE IF NOT EXISTS vehicle_trail (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    acc_m REAL NOT NULL,
                    heading_deg REAL,
                    speed_mps REAL,
                    gps_mode TEXT NOT NULL DEFAULT 'real'
                );
                CREATE INDEX IF NOT EXISTS idx_trail_session ON vehicle_trail(session_id, id);
                """
            )
            c.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_rev(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key='rev'").fetchone()
            return int(row["value"]) if row else 1

    def _bump_rev(self) -> int:
        self._conn.execute("UPDATE meta SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT) WHERE key='rev'")
        row = self._conn.execute("SELECT value FROM meta WHERE key='rev'").fetchone()
        return int(row["value"]) if row else 1

    def start_session(
        self,
        session_id: str,
        source_type: str,
        label: str,
        gps_mode: str = "real",
        road_class: str = "arterial",
        exposure: float = 0.8,
        meta: dict | None = None,
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions(session_id, source_type, label, gps_mode, road_class, exposure, started_at, meta_json)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    source_type=excluded.source_type,
                    label=excluded.label,
                    gps_mode=excluded.gps_mode,
                    road_class=excluded.road_class,
                    exposure=excluded.exposure,
                    meta_json=excluded.meta_json
                """,
                (session_id, source_type, label, gps_mode, road_class, float(exposure), now, json.dumps(meta or {})),
            )
            self._bump_rev()
            self._conn.commit()

    def update_session_progress(
        self,
        session_id: str,
        frames_processed: int | None = None,
        distance_m: float | None = None,
        ended: bool = False,
        gps_mode: str | None = None,
    ) -> None:
        with self._lock:
            sets = []
            vals: list = []
            if frames_processed is not None:
                sets.append("frames_processed=?")
                vals.append(int(frames_processed))
            if distance_m is not None:
                sets.append("distance_m=?")
                vals.append(float(distance_m))
            if gps_mode is not None:
                sets.append("gps_mode=?")
                vals.append(gps_mode)
            if ended:
                sets.append("ended_at=?")
                vals.append(time.time())
            if not sets:
                return
            vals.append(session_id)
            self._conn.execute(f"UPDATE sessions SET {', '.join(sets)} WHERE session_id=?", vals)
            self._conn.commit()

    def record_vehicle_point(
        self,
        session_id: str,
        lat: float,
        lon: float,
        acc_m: float = 5.0,
        heading_deg: float | None = None,
        speed_mps: float | None = None,
        ts: float | None = None,
        gps_mode: str = "real",
    ) -> int:
        now = float(ts) if ts is not None else time.time()
        with self._lock:
            # Avoid appending redundant stationary duplicates within 0.4 m
            last = self._conn.execute(
                "SELECT lat, lon, heading_deg FROM vehicle_trail WHERE session_id=? ORDER BY id DESC LIMIT 1",
                (session_id,),
            ).fetchone()
            if last is not None and haversine_m(last["lat"], last["lon"], lat, lon) < 0.4:
                self._conn.execute(
                    "UPDATE vehicle_trail SET ts=?, heading_deg=COALESCE(?, heading_deg) WHERE id=(SELECT MAX(id) FROM vehicle_trail WHERE session_id=?)",
                    (now, heading_deg, session_id),
                )
                self._conn.commit()
                return self.get_rev()

            self._conn.execute(
                """
                INSERT INTO vehicle_trail(session_id, ts, lat, lon, acc_m, heading_deg, speed_mps, gps_mode)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, now, float(lat), float(lon), float(acc_m), heading_deg, speed_mps, gps_mode),
            )
            rev = self._bump_rev()
            self._conn.commit()
            return rev

    def _find_merge_candidate(self, lat: float, lon: float, acc_m: float, merge_radius_m: float):
        c_lat, c_lon = _grid_cell(lat, lon)
        # Search up to 16 m bounding box (covers widened poor-accuracy radius <=15 m)
        max_search_m = max(float(merge_radius_m), 16.0)
        d_lat_cells = max(1, math.ceil((max_search_m / 111_320.0) / CELL_DEG_LAT) + 1)
        cos_lat = max(0.1, math.cos(math.radians(lat)))
        d_lon_cells = max(1, math.ceil((max_search_m / (111_320.0 * cos_lat)) / CELL_DEG_LON) + 1)

        rows = self._conn.execute(
            """
            SELECT * FROM potholes
            WHERE cell_lat BETWEEN ? AND ? AND cell_lon BETWEEN ? AND ?
            """,
            (c_lat - d_lat_cells, c_lat + d_lat_cells, c_lon - d_lon_cells, c_lon + d_lon_cells),
        ).fetchall()

        best_row = None
        best_dist = float("inf")
        for row in rows:
            dist = haversine_m(lat, lon, float(row["lat"]), float(row["lon"]))
            eff_r = effective_merge_radius_m(merge_radius_m, float(row["acc_m"]), acc_m)
            if dist <= eff_r and dist < best_dist:
                best_dist = dist
                best_row = row
        return best_row, best_dist

    def _save_crop_for(self, pothole_id: str, report: TrackReport) -> str:
        raw = report.crop_jpeg
        if raw is None and report.crop_bgr is not None:
            raw = encode_small_crop_jpeg(report.crop_bgr, privacy_blur=report.privacy_blur)
        if not raw:
            return ""
        rel_name = f"{pothole_id}.jpg"
        dest = self.crops_dir / rel_name
        dest.write_bytes(raw)
        return rel_name

    def upsert_track_report(self, report: TrackReport, refine_existing: bool = False) -> dict:
        """Merge or insert a pothole track report idempotently by report_id.

        When `refine_existing=False` (default), a duplicate `report_id` is a strict
        no-op so retries never double count. When `refine_existing=True` (used only
        for live progressive refinement of an active in-memory track), crop/severity/
        area improvements apply cleanly without incrementing `obs_count`.
        """
        votes = {k: int(report.severity_votes.get(k, 0)) for k in SEV_NAMES}
        if sum(votes.values()) <= 0:
            votes = {"low": 1, "medium": 0, "high": 0}
        sev_single = _vote_severity(votes)
        crop_score = float(report.mean_conf) * max(1e-4, float(report.max_area_ratio))

        with self._lock:
            existing_obs = self._conn.execute(
                "SELECT * FROM observations WHERE report_id=?",
                (report.report_id,),
            ).fetchone()

            if existing_obs is not None:
                if not refine_existing:
                    p = self._conn.execute("SELECT id, obs_count, score, band FROM potholes WHERE id=?", (existing_obs["pothole_id"],)).fetchone()
                    return {
                        "pothole_id": existing_obs["pothole_id"],
                        "merged": bool(existing_obs["merged"]),
                        "duplicate": True,
                        "obs_count": int(p["obs_count"]) if p else 1,
                        "score": float(p["score"]) if p else 0.0,
                        "band": p["band"] if p else "P3",
                    }
                return self._refine_live_track(existing_obs, report, votes, sev_single, crop_score)

            # Ensure session row exists even when ingesting standalone report
            self._conn.execute(
                """
                INSERT OR IGNORE INTO sessions(session_id, source_type, label, gps_mode, exposure, started_at)
                VALUES(?, 'ingest', ?, ?, ?, ?)
                """,
                (report.session_id, report.session_id, report.gps_mode, float(report.exposure), float(report.observed_at)),
            )

            match_row, match_dist = self._find_merge_candidate(
                report.lat, report.lon, report.acc_m, report.merge_radius_m
            )

            w_new = _acc_weight(report.acc_m)
            conf_w = max(1, int(report.frames_seen))
            if match_row is not None:
                pid = match_row["id"]
                w_old = float(match_row["weight_sum"])
                w_tot = w_old + w_new
                new_lat = (float(match_row["lat"]) * w_old + report.lat * w_new) / w_tot
                new_lon = (float(match_row["lon"]) * w_old + report.lon * w_new) / w_tot
                # Effective accuracy of weighted mean drops conservatively (clamped >= 2 m)
                new_acc = max(2.0, min(30.0, math.sqrt(1.0 / max(w_tot, 1e-6))))

                merged_votes = json.loads(match_row["severity_votes_json"])
                for k in SEV_NAMES:
                    merged_votes[k] = int(merged_votes.get(k, 0)) + votes[k]
                voted_sev = _vote_severity(merged_votes)

                new_obs_count = int(match_row["obs_count"]) + 1
                new_frames_total = int(match_row["frames_seen_total"]) + conf_w
                new_first = min(float(match_row["first_seen"]), float(report.observed_at))
                new_last = max(float(match_row["last_seen"]), float(report.observed_at))
                new_max_area = max(float(match_row["max_area_ratio"]), float(report.max_area_ratio))

                old_cw = float(match_row["conf_weight_sum"])
                new_cw = old_cw + conf_w
                new_conf = (float(match_row["mean_conf"]) * old_cw + float(report.mean_conf) * conf_w) / new_cw
                new_exp = max(float(match_row["exposure"]), float(report.exposure))

                new_score = priority_score(SEV_LEVEL[voted_sev], new_max_area, new_conf, new_exp)
                new_band = priority_band(new_score)

                crop_path = match_row["best_crop_path"] or ""
                best_crop_score = float(match_row["best_crop_score"])
                if not crop_path or crop_score >= best_crop_score:
                    saved = self._save_crop_for(pid, report)
                    if saved:
                        crop_path = saved
                        best_crop_score = crop_score

                sids = json.loads(match_row["source_session_ids"])
                if report.session_id not in sids:
                    sids.append(report.session_id)

                # Quality keeps better quality if GPS fix was good
                qual_rank = {"good": 3, "medium": 2, "low": 1}
                old_q = match_row["geo_quality"]
                new_q = report.geo_quality if qual_rank.get(report.geo_quality, 0) >= qual_rank.get(old_q, 0) else old_q
                gps_mode = "real" if ("real" in (match_row["gps_mode"], report.gps_mode)) else "simulated"
                c_lat, c_lon = _grid_cell(new_lat, new_lon)
                new_merges = int(match_row["dedup_merges"]) + 1

                self._conn.execute(
                    """
                    UPDATE potholes SET
                        cell_lat=?, cell_lon=?, lat=?, lon=?, weight_sum=?, acc_m=?,
                        severity=?, severity_votes_json=?, score=?, band=?,
                        obs_count=?, frames_seen_total=?, first_seen=?, last_seen=?,
                        max_area_ratio=?, mean_conf=?, conf_weight_sum=?, exposure=?,
                        geo_quality=?, gps_mode=?, best_crop_path=?, best_crop_score=?,
                        source_session_ids=?, dedup_merges=?
                    WHERE id=?
                    """,
                    (
                        c_lat, c_lon, new_lat, new_lon, w_tot, new_acc,
                        voted_sev, json.dumps(merged_votes), new_score, new_band,
                        new_obs_count, new_frames_total, new_first, new_last,
                        new_max_area, round(new_conf, 4), new_cw, new_exp,
                        new_q, gps_mode, crop_path, best_crop_score,
                        json.dumps(sids), new_merges, pid,
                    ),
                )
                merged_flag = 1
                self._conn.execute(
                    "UPDATE sessions SET track_count=track_count+1, merged_count=merged_count+1 WHERE session_id=?",
                    (report.session_id,),
                )
                final_score, final_band, final_obs = new_score, new_band, new_obs_count
            else:
                pid = str(uuid.uuid4())
                c_lat, c_lon = _grid_cell(report.lat, report.lon)
                crop_path = self._save_crop_for(pid, report)
                best_crop_score = crop_score if crop_path else 0.0
                score = priority_score(SEV_LEVEL[sev_single], float(report.max_area_ratio), float(report.mean_conf), float(report.exposure))
                pband = priority_band(score)
                self._conn.execute(
                    """
                    INSERT INTO potholes(
                        id, cell_lat, cell_lon, lat, lon, weight_sum, acc_m,
                        severity, severity_votes_json, score, band,
                        obs_count, frames_seen_total, first_seen, last_seen,
                        max_area_ratio, mean_conf, conf_weight_sum, exposure,
                        geo_quality, gps_mode, best_crop_path, best_crop_score,
                        source_session_ids, dedup_merges
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (
                        pid, c_lat, c_lon, float(report.lat), float(report.lon), w_new, float(report.acc_m),
                        sev_single, json.dumps(votes), score, pband,
                        conf_w, float(report.observed_at), float(report.observed_at),
                        float(report.max_area_ratio), round(float(report.mean_conf), 4), float(conf_w), float(report.exposure),
                        report.geo_quality, report.gps_mode, crop_path, best_crop_score,
                        json.dumps([report.session_id]),
                    ),
                )
                merged_flag = 0
                self._conn.execute(
                    "UPDATE sessions SET track_count=track_count+1 WHERE session_id=?",
                    (report.session_id,),
                )
                final_score, final_band, final_obs = score, pband, 1

            self._conn.execute(
                """
                INSERT INTO observations(
                    report_id, pothole_id, session_id, track_id, lat, lon, acc_m, heading_deg,
                    severity, severity_votes_json, max_area_ratio, mean_conf, frames_seen,
                    exposure, geo_quality, gps_mode, observed_at, merged, crop_score
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.report_id, pid, report.session_id, int(report.track_id),
                    float(report.lat), float(report.lon), float(report.acc_m), report.heading_deg,
                    sev_single, json.dumps(votes), float(report.max_area_ratio), float(report.mean_conf),
                    int(report.frames_seen), float(report.exposure), report.geo_quality, report.gps_mode,
                    float(report.observed_at), merged_flag, crop_score,
                ),
            )
            rev = self._bump_rev()
            self._conn.commit()
            return {
                "pothole_id": pid,
                "merged": bool(merged_flag),
                "duplicate": False,
                "distance_m": round(match_dist, 2) if merged_flag else None,
                "obs_count": final_obs,
                "score": final_score,
                "band": final_band,
                "rev": rev,
            }

    def _refine_live_track(self, existing_obs, report: TrackReport, votes: dict[str, int], sev_single: str, crop_score: float) -> dict:
        """Apply incremental within-track crop/area/vote refinement without double-counting obs_count."""
        pid = existing_obs["pothole_id"]
        row = self._conn.execute("SELECT * FROM potholes WHERE id=?", (pid,)).fetchone()
        if row is None:
            return {"pothole_id": pid, "merged": False, "duplicate": True, "obs_count": 0, "score": 0.0, "band": "P3"}

        prev_votes = json.loads(existing_obs["severity_votes_json"])
        p_votes = json.loads(row["severity_votes_json"])
        for k in SEV_NAMES:
            delta = max(0, votes[k] - int(prev_votes.get(k, 0)))
            p_votes[k] = int(p_votes.get(k, 0)) + delta
        voted_sev = _vote_severity(p_votes)

        frames_delta = max(0, int(report.frames_seen) - int(existing_obs["frames_seen"]))
        new_frames_total = int(row["frames_seen_total"]) + frames_delta
        new_max_area = max(float(row["max_area_ratio"]), float(report.max_area_ratio))
        new_last = max(float(row["last_seen"]), float(report.observed_at))
        new_exp = max(float(row["exposure"]), float(report.exposure))

        old_cw = float(row["conf_weight_sum"])
        new_cw = max(1.0, old_cw + frames_delta)
        # Re-adjust conf slightly with newest mean_conf across frames_seen
        old_conf_contrib = float(existing_obs["mean_conf"]) * int(existing_obs["frames_seen"])
        new_conf_contrib = float(report.mean_conf) * int(report.frames_seen)
        new_conf = max(0.0, min(1.0, (float(row["mean_conf"]) * old_cw - old_conf_contrib + new_conf_contrib) / new_cw))

        crop_path = row["best_crop_path"] or ""
        best_crop_score = float(row["best_crop_score"])
        if not crop_path or crop_score > best_crop_score:
            saved = self._save_crop_for(pid, report)
            if saved:
                crop_path = saved
                best_crop_score = crop_score

        new_score = priority_score(SEV_LEVEL[voted_sev], new_max_area, new_conf, new_exp)
        new_band = priority_band(new_score)

        self._conn.execute(
            """
            UPDATE potholes SET
                severity=?, severity_votes_json=?, score=?, band=?,
                frames_seen_total=?, last_seen=?, max_area_ratio=?, mean_conf=?, conf_weight_sum=?,
                exposure=?, best_crop_path=?, best_crop_score=?
            WHERE id=?
            """,
            (
                voted_sev, json.dumps(p_votes), new_score, new_band,
                new_frames_total, new_last, new_max_area, round(new_conf, 4), new_cw,
                new_exp, crop_path, best_crop_score, pid,
            ),
        )
        self._conn.execute(
            """
            UPDATE observations SET
                severity=?, severity_votes_json=?, max_area_ratio=?, mean_conf=?, frames_seen=?,
                observed_at=?, crop_score=?
            WHERE report_id=?
            """,
            (
                sev_single, json.dumps(votes), float(report.max_area_ratio), float(report.mean_conf),
                int(report.frames_seen), float(report.observed_at), crop_score, report.report_id,
            ),
        )
        rev = self._bump_rev()
        self._conn.commit()
        return {
            "pothole_id": pid,
            "merged": bool(existing_obs["merged"]),
            "duplicate": False,
            "refined": True,
            "obs_count": int(row["obs_count"]),
            "score": new_score,
            "band": new_band,
            "rev": rev,
        }

    def list_potholes(
        self,
        bands: set[str] | None = None,
        min_conf: float = 0.0,
        window: str = "all",
        now_ts: float | None = None,
        limit: int | None = None,
    ) -> list[dict]:
        now = time.time() if now_ts is None else float(now_ts)
        clauses = ["mean_conf >= ?"]
        params: list = [float(min_conf)]

        if bands is not None:
            clean_bands = [b for b in bands if b in {"P1", "P2", "P3"}]
            if clean_bands:
                marks = ",".join("?" for _ in clean_bands)
                clauses.append(f"band IN ({marks})")
                params.extend(clean_bands)
            else:
                return []

        window_sec = {"live": 300.0, "1h": 3600.0, "24h": 86_400.0}.get(window)
        if window_sec is not None:
            clauses.append("last_seen >= ?")
            params.append(now - window_sec)

        sql = f"SELECT * FROM potholes WHERE {' AND '.join(clauses)} ORDER BY score DESC, last_seen DESC"
        if limit is not None and limit > 0:
            sql += f" LIMIT {int(limit)}"

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        out = []
        for idx, r in enumerate(rows, 1):
            crop = r["best_crop_path"] or ""
            out.append({
                "rank": idx,
                "id": r["id"],
                "lat": round(float(r["lat"]), 7),
                "lon": round(float(r["lon"]), 7),
                "acc_m": round(float(r["acc_m"]), 1),
                "severity": r["severity"],
                "score": round(float(r["score"]), 1),
                "band": r["band"],
                "obs_count": int(r["obs_count"]),
                "dedup_merges": int(r["dedup_merges"]),
                "frames_seen_total": int(r["frames_seen_total"]),
                "first_seen": float(r["first_seen"]),
                "last_seen": float(r["last_seen"]),
                "max_area_ratio": round(float(r["max_area_ratio"]), 5),
                "max_area_pct": round(100.0 * float(r["max_area_ratio"]), 2),
                "mean_conf": round(float(r["mean_conf"]), 3),
                "geo_quality": r["geo_quality"],
                "gps_mode": r["gps_mode"],
                "best_crop_path": crop,
                "crop_url": f"/api/crop/{r['id']}.jpg" if crop else "",
                "source_session_ids": json.loads(r["source_session_ids"]),
            })
        return out

    def list_sessions(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [
            {
                "session_id": r["session_id"],
                "source_type": r["source_type"],
                "label": r["label"],
                "gps_mode": r["gps_mode"],
                "road_class": r["road_class"],
                "exposure": float(r["exposure"]),
                "started_at": float(r["started_at"]),
                "ended_at": float(r["ended_at"]) if r["ended_at"] is not None else None,
                "frames_processed": int(r["frames_processed"]),
                "distance_m": round(float(r["distance_m"]), 1),
                "track_count": int(r["track_count"]),
                "merged_count": int(r["merged_count"]),
            }
            for r in rows
        ]

    def list_vehicle_paths(self, window: str = "all", now_ts: float | None = None) -> tuple[list[dict], dict | None]:
        """Return polyline paths per session plus latest vehicle marker."""
        now = time.time() if now_ts is None else float(now_ts)
        window_sec = {"live": 300.0, "1h": 3600.0, "24h": 86_400.0}.get(window)
        with self._lock:
            if window_sec is not None:
                rows = self._conn.execute(
                    "SELECT * FROM vehicle_trail WHERE ts >= ? ORDER BY session_id, id",
                    (now - window_sec,),
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM vehicle_trail ORDER BY session_id, id").fetchall()

        paths_by_session: dict[str, dict] = {}
        latest = None
        for r in rows:
            sid = r["session_id"]
            if sid not in paths_by_session:
                paths_by_session[sid] = {"session_id": sid, "gps_mode": r["gps_mode"], "path": []}
            paths_by_session[sid]["path"].append([float(r["lon"]), float(r["lat"])])
            if latest is None or float(r["ts"]) >= latest["ts"]:
                latest = {
                    "session_id": sid,
                    "lat": float(r["lat"]),
                    "lon": float(r["lon"]),
                    "heading_deg": float(r["heading_deg"]) if r["heading_deg"] is not None else 0.0,
                    "speed_mps": float(r["speed_mps"]) if r["speed_mps"] is not None else 0.0,
                    "acc_m": float(r["acc_m"]),
                    "ts": float(r["ts"]),
                    "gps_mode": r["gps_mode"],
                }
        paths = [v for v in paths_by_session.values() if len(v["path"]) >= 2]
        return paths, latest

    def get_stats(self) -> dict:
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) FROM potholes").fetchone()[0]
            p1 = self._conn.execute("SELECT COUNT(*) FROM potholes WHERE band='P1'").fetchone()[0]
            p2 = self._conn.execute("SELECT COUNT(*) FROM potholes WHERE band='P2'").fetchone()[0]
            p3 = self._conn.execute("SELECT COUNT(*) FROM potholes WHERE band='P3'").fetchone()[0]
            merges = self._conn.execute("SELECT COALESCE(SUM(dedup_merges), 0) FROM potholes").fetchone()[0]
            obs_total = self._conn.execute("SELECT COALESCE(SUM(obs_count), 0) FROM potholes").fetchone()[0]
            dist_m = self._conn.execute("SELECT COALESCE(SUM(distance_m), 0.0) FROM sessions").fetchone()[0]
            sim_cnt = self._conn.execute("SELECT COUNT(*) FROM potholes WHERE gps_mode='simulated'").fetchone()[0]
        return {
            "total": int(total),
            "p1": int(p1),
            "p2": int(p2),
            "p3": int(p3),
            "duplicates_merged": int(merges),
            "total_observations": int(obs_total),
            "km_mapped": round(float(dist_m) / 1000.0, 3),
            "has_simulated": bool(sim_cnt > 0),
        }

    def export_geojson(self, **filters) -> dict:
        rows = self.list_potholes(**filters)
        return {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
                    "properties": r,
                }
                for r in rows
            ],
        }

    def export_csv(self, **filters) -> str:
        rows = self.list_potholes(**filters)
        cols = [
            "rank", "id", "band", "score", "severity", "obs_count", "dedup_merges",
            "lat", "lon", "acc_m", "max_area_ratio", "max_area_pct", "mean_conf",
            "geo_quality", "gps_mode", "first_seen", "last_seen", "source_session_ids", "best_crop_path",
        ]
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols)
        w.writeheader()
        for r in rows:
            flat = dict(r)
            flat["source_session_ids"] = ";".join(r["source_session_ids"])
            w.writerow({k: flat.get(k, "") for k in cols})
        return buf.getvalue()

    def get_crop_bytes(self, pothole_id: str) -> bytes | None:
        clean_id = pothole_id.removesuffix(".jpg")
        with self._lock:
            row = self._conn.execute("SELECT best_crop_path FROM potholes WHERE id=?", (clean_id,)).fetchone()
        if row is None or not row["best_crop_path"]:
            return None
        path = self.crops_dir / row["best_crop_path"]
        return path.read_bytes() if path.is_file() else None

    def reset_all(self, confirm: bool = False) -> int:
        if not confirm:
            raise ValueError("Reset requires confirm=True.")
        with self._lock:
            for table in ("observations", "potholes", "vehicle_trail", "sessions"):
                self._conn.execute(f"DELETE FROM {table}")
            rev = self._bump_rev()
            self._conn.commit()
        for f in self.crops_dir.glob("*.jpg"):
            f.unlink(missing_ok=True)
        return rev
