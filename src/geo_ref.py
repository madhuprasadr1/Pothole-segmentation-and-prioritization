"""Monocular pinhole + flat-ground geo-referencing and GPS filtering utilities.

Note on accuracy:
    Distance projection assumes a flat ground plane directly ahead of a
    forward-looking camera at known mounting height, downward pitch, and
    horizontal field of view. Combined with consumer GNSS accuracy (3-15 m),
    projected coordinates are intended for municipal corridor prioritization,
    not survey-grade cadastral measurement.
"""
from __future__ import annotations

import csv
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

EARTH_RADIUS_M = 6_378_137.0
MAX_ACCURACY_M = 30.0
DEFAULT_CAMERA_HEIGHT_M = 1.2
DEFAULT_CAMERA_PITCH_DEG = 12.0
DEFAULT_HFOV_DEG = 70.0
MIN_GROUND_DIST_M = 2.0
MAX_GROUND_DIST_M = 25.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres between two WGS-84 coordinates."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial true bearing in degrees [0, 360) from point 1 to point 2."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def offset_lat_lon(lat: float, lon: float, distance_m: float, heading_deg: float) -> tuple[float, float]:
    """Offset (lat, lon) forward by `distance_m` along `heading_deg` (degrees clockwise from North)."""
    if distance_m == 0.0:
        return float(lat), float(lon)
    ang_dist = distance_m / EARTH_RADIUS_M
    brng = math.radians(heading_deg)
    phi1 = math.radians(lat)
    lam1 = math.radians(lon)

    sin_phi2 = math.sin(phi1) * math.cos(ang_dist) + math.cos(phi1) * math.sin(ang_dist) * math.cos(brng)
    phi2 = math.asin(max(-1.0, min(1.0, sin_phi2)))
    y = math.sin(brng) * math.sin(ang_dist) * math.cos(phi1)
    x = math.cos(ang_dist) - math.sin(phi1) * math.sin(phi2)
    lam2 = lam1 + math.atan2(y, x)

    lon2 = (math.degrees(lam2) + 540.0) % 360.0 - 180.0
    return math.degrees(phi2), lon2


def estimate_ground_distance_m(
    y_bottom_px: float,
    frame_h: int,
    frame_w: int,
    camera_height_m: float = DEFAULT_CAMERA_HEIGHT_M,
    camera_pitch_deg: float = DEFAULT_CAMERA_PITCH_DEG,
    hfov_deg: float = DEFAULT_HFOV_DEG,
    d_min: float = MIN_GROUND_DIST_M,
    d_max: float = MAX_GROUND_DIST_M,
) -> tuple[float, float]:
    """Estimate flat-ground forward distance `d = h / tan(angle)` clamped to `[d_min, d_max]`.

    Args:
        y_bottom_px: Bottom-centre pixel row of the pothole mask in full-frame pixels.
        frame_h: Full frame height in pixels.
        frame_w: Full frame width in pixels.
        camera_height_m: Camera mounting height above road surface (m).
        camera_pitch_deg: Camera downward pitch angle below horizontal (deg).
        hfov_deg: Horizontal camera field of view (deg).
        d_min: Minimum clamped distance (m).
        d_max: Maximum clamped distance (m).

    Returns:
        (distance_m, angle_below_horizon_deg)
    """
    if frame_w <= 0 or frame_h <= 0:
        raise ValueError(f"Frame dimensions must be positive, got ({frame_w}, {frame_h}).")
    if camera_height_m <= 0:
        raise ValueError(f"camera_height_m must be positive, got {camera_height_m}.")
    hfov_clamped = max(10.0, min(160.0, float(hfov_deg)))
    fy = (frame_w / 2.0) / math.tan(math.radians(hfov_clamped) / 2.0)
    dy = float(y_bottom_px) - (frame_h / 2.0)
    alpha_rad = math.atan2(dy, fy)
    dep_rad = math.radians(float(camera_pitch_deg)) + alpha_rad
    angle_deg = math.degrees(dep_rad)

    if dep_rad <= math.radians(0.5):
        raw_d = float(d_max)
    else:
        raw_d = float(camera_height_m) / math.tan(dep_rad)
    return max(float(d_min), min(float(d_max), raw_d)), angle_deg


@dataclass
class GpsFix:
    lat: float
    lon: float
    acc_m: float
    heading_deg: float | None
    speed_mps: float | None
    ts: float
    gps_mode: str = "real"
    geo_quality: str = "good"


def _finite_float(val) -> float | None:
    if val is None or val == "":
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


class GpsFilter:
    """Per-session GPS cleaner, EMA smoother, and heading/projection resolver."""

    def __init__(
        self,
        max_accuracy_m: float = MAX_ACCURACY_M,
        ema_alpha: float = 0.45,
        min_speed_for_heading_mps: float = 1.0,
    ):
        self.max_accuracy_m = float(max_accuracy_m)
        self.ema_alpha = float(ema_alpha)
        self.min_speed_for_heading_mps = float(min_speed_for_heading_mps)

        self.latest_fix: GpsFix | None = None
        self.history: list[GpsFix] = []
        self._ema_lat: float | None = None
        self._ema_lon: float | None = None
        self._anchor_lat: float | None = None
        self._anchor_lon: float | None = None
        self._anchor_ts: float | None = None
        self.total_distance_m: float = 0.0
        self.accepted_fixes: int = 0
        self.rejected_poor_accuracy: int = 0

    def update(
        self,
        lat,
        lon,
        acc_m=None,
        heading_deg=None,
        speed_mps=None,
        ts=None,
        gps_mode: str = "real",
    ) -> GpsFix | None:
        """Validate, smooth, and store an incoming GPS fix. Returns None if unusable or acc > 30 m."""
        lat_f = _finite_float(lat)
        lon_f = _finite_float(lon)
        if lat_f is None or lon_f is None:
            return None
        if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
            return None

        acc_f = _finite_float(acc_m)
        if acc_f is None or acc_f < 0.0:
            acc_f = 3.0 if gps_mode == "simulated" else 15.0
        elif acc_f == 0.0:
            acc_f = 1.0
        if acc_f > self.max_accuracy_m:
            self.rejected_poor_accuracy += 1
            return None

        now_ts = _finite_float(ts)
        if now_ts is None:
            now_ts = time.time()

        hdg_f = _finite_float(heading_deg)
        if hdg_f is not None:
            hdg_f = hdg_f % 360.0
        spd_f = _finite_float(speed_mps)
        if spd_f is not None and spd_f < 0.0:
            spd_f = None

        # EMA position smoothing (reset if teleporting > 100 m or first point)
        if self._ema_lat is None or self._ema_lon is None:
            smooth_lat, smooth_lon = lat_f, lon_f
        else:
            step_m = haversine_m(self._ema_lat, self._ema_lon, lat_f, lon_f)
            if step_m > 100.0 or (self.latest_fix and (now_ts - self.latest_fix.ts) > 20.0):
                smooth_lat, smooth_lon = lat_f, lon_f
            else:
                a = self.ema_alpha
                smooth_lat = a * lat_f + (1.0 - a) * self._ema_lat
                smooth_lon = a * lon_f + (1.0 - a) * self._ema_lon

        if self.latest_fix is not None:
            seg_m = haversine_m(self.latest_fix.lat, self.latest_fix.lon, smooth_lat, smooth_lon)
            if 0.0 < seg_m < 200.0:
                self.total_distance_m += seg_m

        self._ema_lat, self._ema_lon = smooth_lat, smooth_lon

        # Compute speed & derived heading from last two fixes when device heading absent
        derived_heading = None
        if self._anchor_lat is not None and self._anchor_lon is not None and self._anchor_ts is not None:
            dist_m = haversine_m(self._anchor_lat, self._anchor_lon, smooth_lat, smooth_lon)
            dt = now_ts - self._anchor_ts
            est_speed = spd_f if spd_f is not None else (dist_m / dt if dt > 0.05 else 0.0)
            if spd_f is None:
                spd_f = est_speed
            if dist_m >= 0.5 and est_speed > self.min_speed_for_heading_mps:
                derived_heading = bearing_deg(self._anchor_lat, self._anchor_lon, smooth_lat, smooth_lon)
            if dist_m >= 1.5 or dt >= 2.0:
                self._anchor_lat, self._anchor_lon, self._anchor_ts = smooth_lat, smooth_lon, now_ts
        else:
            self._anchor_lat, self._anchor_lon, self._anchor_ts = smooth_lat, smooth_lon, now_ts

        eff_heading = hdg_f if hdg_f is not None else derived_heading
        if eff_heading is None:
            geo_quality = "low"
        elif acc_f <= 12.0:
            geo_quality = "good"
        else:
            geo_quality = "medium"

        fix = GpsFix(
            lat=smooth_lat,
            lon=smooth_lon,
            acc_m=acc_f,
            heading_deg=eff_heading,
            speed_mps=spd_f,
            ts=now_ts,
            gps_mode=gps_mode,
            geo_quality=geo_quality,
        )
        self.latest_fix = fix
        self.history.append(fix)
        if len(self.history) > 200:
            self.history.pop(0)
        self.accepted_fixes += 1
        return fix

    def fix_near(self, ts: float | None = None) -> GpsFix | None:
        if not self.history:
            return None
        if ts is None:
            return self.latest_fix
        return min(self.history, key=lambda fx: abs(fx.ts - ts))

    def project_detection(
        self,
        y_bottom_px: float,
        frame_w: int,
        frame_h: int,
        camera_height_m: float = DEFAULT_CAMERA_HEIGHT_M,
        camera_pitch_deg: float = DEFAULT_CAMERA_PITCH_DEG,
        hfov_deg: float = DEFAULT_HFOV_DEG,
        ts: float | None = None,
    ) -> tuple[float, float, float, float | None, str, str, float] | None:
        """Project a detection to ground coordinates using pinhole + flat-ground offset.

        Returns:
            (lat, lon, acc_m, heading_deg, geo_quality, gps_mode, ground_distance_m)
            or None if no usable GPS fix exists yet.
        """
        fix = self.fix_near(ts)
        if fix is None:
            return None
        if fix.heading_deg is None:
            return (fix.lat, fix.lon, fix.acc_m, None, "low", fix.gps_mode, 0.0)
        dist_m, _ = estimate_ground_distance_m(
            y_bottom_px=y_bottom_px,
            frame_h=frame_h,
            frame_w=frame_w,
            camera_height_m=camera_height_m,
            camera_pitch_deg=camera_pitch_deg,
            hfov_deg=hfov_deg,
        )
        proj_lat, proj_lon = offset_lat_lon(fix.lat, fix.lon, dist_m, fix.heading_deg)
        return (proj_lat, proj_lon, fix.acc_m, fix.heading_deg, fix.geo_quality, fix.gps_mode, dist_m)


def parse_route_csv(text: str) -> list[tuple[float, float, float | None]]:
    """Parse CSV route points with lat,lon and optional time_s columns."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    reader = csv.DictReader(lines)
    pts: list[tuple[float, float, float | None]] = []
    if reader.fieldnames and any(k.lower() in {"lat", "latitude"} for k in reader.fieldnames):
        lower = {k.lower(): k for k in reader.fieldnames}
        lat_k = lower.get("lat") or lower["latitude"]
        lon_k = lower.get("lon") or lower.get("lng") or lower["longitude"]
        t_k = lower.get("time_s") or lower.get("time") or lower.get("t")
        for row in reader:
            la = _finite_float(row.get(lat_k))
            lo = _finite_float(row.get(lon_k))
            tt = _finite_float(row.get(t_k)) if t_k else None
            if la is not None and lo is not None:
                pts.append((la, lo, tt))
    else:
        for raw in lines:
            parts = [p.strip() for p in raw.split(",")]
            if len(parts) >= 2:
                la = _finite_float(parts[0])
                lo = _finite_float(parts[1])
                if la is not None and lo is not None:
                    pts.append((la, lo, None))
    return pts


def parse_gpx_points(text: str) -> list[tuple[float, float, float | None]]:
    """Parse GPX trkpt/rtept/wpt coordinates into [(lat, lon, None), ...]."""
    root = ET.fromstring(text)
    pts: list[tuple[float, float, float | None]] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag in {"trkpt", "rtept", "wpt"}:
            la = _finite_float(elem.attrib.get("lat"))
            lo = _finite_float(elem.attrib.get("lon"))
            if la is not None and lo is not None:
                pts.append((la, lo, None))
    return pts


def interpolate_polyline_at_time(
    points: list[tuple[float, float, float | None]],
    elapsed_s: float,
    speed_mps: float = 8.0,
) -> tuple[float, float, float]:
    """Interpolate (lat, lon, heading_deg) along a route polyline at `elapsed_s` seconds."""
    if not points:
        raise ValueError("Route has no points.")
    if len(points) == 1:
        return points[0][0], points[0][1], 0.0

    # Use explicit timestamps when every point provides time_s
    if all(p[2] is not None for p in points):
        times = [float(p[2]) for p in points]
        t_min, t_max = times[0], times[-1]
        span = max(0.0, t_max - t_min)
        t_target = t_min + (elapsed_s % span if span > 0 else 0.0)
        for i in range(len(points) - 1):
            t0, t1 = times[i], times[i + 1]
            if t0 <= t_target <= t1 or i == len(points) - 2:
                frac = (t_target - t0) / max(1e-6, t1 - t0)
                frac = max(0.0, min(1.0, frac))
                la = points[i][0] + frac * (points[i + 1][0] - points[i][0])
                lo = points[i][1] + frac * (points[i + 1][1] - points[i][1])
                hdg = bearing_deg(points[i][0], points[i][1], points[i + 1][0], points[i + 1][1])
                return la, lo, hdg

    seg_lens = [haversine_m(points[i][0], points[i][1], points[i + 1][0], points[i + 1][1]) for i in range(len(points) - 1)]
    total_len = sum(seg_lens)
    if total_len <= 1e-3:
        return points[0][0], points[0][1], 0.0

    dist_target = (max(0.0, elapsed_s) * max(0.5, speed_mps)) % total_len
    acc = 0.0
    for i, slen in enumerate(seg_lens):
        if acc + slen >= dist_target or i == len(seg_lens) - 1:
            frac = (dist_target - acc) / max(1e-6, slen)
            frac = max(0.0, min(1.0, frac))
            la = points[i][0] + frac * (points[i + 1][0] - points[i][0])
            lo = points[i][1] + frac * (points[i + 1][1] - points[i][1])
            hdg = bearing_deg(points[i][0], points[i][1], points[i + 1][0], points[i + 1][1])
            return la, lo, hdg
        acc += slen
    return points[-1][0], points[-1][1], 0.0
