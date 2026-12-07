"""Step 6: real-time pothole detection on a video file or webcam.

  python src/infer_video.py --source videos/sample_video.mp4 --roi-top 0.35
  python src/infer_video.py --source 0                      # webcam
  python src/infer_video.py --source videos/a.mp4 --no-show # headless, only saves results

Per frame : YOLO26 instance segmentation + ByteTrack (each physical pothole keeps one ID)
Per pothole: severity (RGB classifier if weights/severity_best.pt exists, else area heuristic),
             repair-priority score, optional GPS position + GeoJSON export.
Outputs   : runs/infer/<name>/annotated.mp4, detections.csv, priority_report.csv,
            summary.json, crops/, (optional) priority_report.geojson
Keys      : q = quit, space = pause
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from priority import ROAD_EXPOSURE, band, priority_score
from utils import ROOT, SEV_COLORS, SEV_LEVEL, SEV_NAMES, device_arg

_BOTSORT_POTHOLE_YAML = Path(__file__).resolve().parent / "botsort_pothole.yaml"
DEFAULT_TRACKER = str(_BOTSORT_POTHOLE_YAML) if _BOTSORT_POTHOLE_YAML.is_file() else "bytetrack.yaml"
DEFAULT_POLY_WEIGHTS = ROOT / "weights" / "pothole_seg_poly100.pt"


def _overlap_metrics(box_a, box_b) -> tuple[float, float]:
    """Return (IoU, intersection / min_box_area) for two [x1, y1, x2, y2] boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = max(1e-6, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1e-6, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / max(1e-6, area_a + area_b - inter), inter / min(area_a, area_b)


def _extract_ultralytics_dets(res, dx: int = 0, dy: int = 0, min_conf: float = 0.0) -> list[dict]:
    """Convert Ultralytics segmentation Result to offset-adjusted polygon dicts."""
    out = []
    if res.boxes is None or len(res.boxes) == 0 or res.masks is None:
        return out
    xyxy = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    for box, cf, poly in zip(xyxy, confs, res.masks.xy):
        if float(cf) < min_conf or len(poly) < 3:
            continue
        p = poly.copy()
        p[:, 0] += dx
        p[:, 1] += dy
        out.append({
            "box": [float(box[0] + dx), float(box[1] + dy), float(box[2] + dx), float(box[3] + dy)],
            "conf": float(cf),
            "poly": p,
        })
    return out


def _merge_hybrid_dets(poly_dets: list[dict], primary_dets: list[dict], tile_dets: list[dict], frame_wh: tuple[int, int]) -> list[dict]:
    """Combine crisp polygon masks with high-recall primary and zoomed horizon detections."""
    w, h = frame_wh
    farea = max(1.0, float(w * h))
    clean_poly = [
        d for d in poly_dets
        if not ((cv2.contourArea(d["poly"].astype(np.float32)) / farea) > 0.25 and d["conf"] < 0.40)
    ]
    kept: list[dict] = []
    for d in sorted(clean_poly, key=lambda x: -x["conf"]):
        if all(_overlap_metrics(d["box"], k["box"])[0] < 0.55 and _overlap_metrics(d["box"], k["box"])[1] < 0.72 for k in kept):
            kept.append(d)
    for src in (primary_dets, tile_dets):
        for d in sorted(src, key=lambda x: -x["conf"]):
            if all(_overlap_metrics(d["box"], k["box"])[0] < 0.35 and _overlap_metrics(d["box"], k["box"])[1] < 0.62 for k in kept):
                kept.append(d)
    return kept


def _build_tracker(tracker_cfg: str, fps_in: float):
    """Instantiate an Ultralytics BoT-SORT or ByteTrack tracker from YAML config."""
    import ultralytics
    from ultralytics.trackers import BOTSORT, BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, YAML

    cfg_path = Path(tracker_cfg)
    if not cfg_path.is_file():
        builtin = Path(ultralytics.__file__).resolve().parent / "cfg" / "trackers" / cfg_path.name
        if builtin.is_file():
            cfg_path = builtin
    data = YAML.load(str(cfg_path))
    data.setdefault("frame_rate", max(1, int(round(fps_in or 30.0))))
    cfg = IterableSimpleNamespace(**data)
    cls = BOTSORT if str(getattr(cfg, "tracker_type", "bytetrack")).lower() == "botsort" else BYTETracker
    return cls(args=cfg)


@dataclass
class Track:
    tid: int
    first_frame: int
    first_t: float
    last_frame: int = 0
    n: int = 0
    conf_sum: float = 0.0
    max_area: float = 0.0
    votes: Counter = field(default_factory=Counter)
    best_crop: np.ndarray | None = None
    best_bottom_xy: tuple[float, float] | None = None
    last_t: float = 0.0
    lat: float | None = None
    lon: float | None = None


class PotholeSystem:
    def __init__(self, seg_model, cls_model, args, frame_wh, fps_in, half=False, device=0, poly_model=None):
        self.seg, self.cls, self.a = seg_model, cls_model, args
        self.poly_seg = poly_model
        self.W, self.H = frame_wh
        self.fps_in, self.half, self.device = fps_in, half, device
        self._fp_kw = {"quantize": 16} if half else {}
        default_hybrid = (poly_model is not None) and (not bool(getattr(args, "no_hybrid", False)))
        self.hybrid = bool(getattr(args, "hybrid", default_hybrid))
        self.horizon_tile = bool(getattr(args, "horizon_tile", False))
        self.model_mode = str(getattr(args, "model_mode", "combined") or "combined")
        self._local_tracker = None
        self.tracks: dict[int, Track] = {}
        self.exposure = args.exposure if args.exposure is not None else ROAD_EXPOSURE[args.road_class]
        self.gps = self._load_gps(args.gps_csv)
        self.model_ms = 0.0
        self.model_times_ms: list[float] = []
        self.filtered_oversized = 0
        self.filtered_tiny = 0
        self.last_step_detections: list[dict] = []

        roi_top = float(getattr(args, "roi_top", 0.0))
        roi_bottom = float(getattr(args, "roi_bottom", 1.0))
        self.y_top = max(0, min(self.H - 1, int(round(self.H * roi_top))))
        self.y_bot = max(self.y_top + 1, min(self.H, int(round(self.H * roi_bottom))))
        self.max_area_ratio = float(getattr(args, "max_area_ratio", 0.55))
        self.min_area_ratio = float(getattr(args, "min_area_ratio", 0.0001))

    # ---------- helpers ------------------------------------------------------------
    @staticmethod
    def _load_gps(path):
        if not path:
            return None
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return None
        parsed = sorted((float(r["time_s"]), float(r["lat"]), float(r["lon"])) for r in rows)
        t = np.array([p[0] for p in parsed], dtype=np.float64)
        la = np.array([p[1] for p in parsed], dtype=np.float64)
        lo = np.array([p[2] for p in parsed], dtype=np.float64)
        return t, la, lo

    def _gps_at(self, t):
        if self.gps is None:
            return None, None
        ts, la, lo = self.gps
        return float(np.interp(t, ts, la)), float(np.interp(t, ts, lo))

    def _heuristic_level(self, area):
        lo, hi = self.a.area_thresholds
        return 0 if area < lo else 1 if area < hi else 2

    def _classify(self, frame, box):
        x1, y1, x2, y2 = box
        mx, my = int((x2 - x1) * 0.25), int((y2 - y1) * 0.25)
        crop = frame[max(0, y1 - my): min(self.H, y2 + my), max(0, x1 - mx): min(self.W, x2 + mx)]
        if crop.size == 0 or min(crop.shape[:2]) < 16:
            return None
        r = self.cls.predict(crop, imgsz=224, device=self.device, verbose=False, **self._fp_kw)[0]
        name = r.names[int(r.probs.top1)]
        return SEV_LEVEL.get(str(name).lower())

    def level_of(self, tr: Track) -> int:
        if tr.votes:
            return tr.votes.most_common(1)[0][0]
        return self._heuristic_level(tr.max_area)

    # ---------- main per-frame step -------------------------------------------------
    def _get_or_init_tracker(self, tracker_cfg: str):
        """Fetch active Ultralytics predictor tracker slot or fall back cleanly."""
        predictor = getattr(self.seg, "predictor", None)
        if predictor is not None:
            if not getattr(predictor, "trackers", None):
                predictor.trackers = [_build_tracker(tracker_cfg, self.fps_in)]
            return predictor.trackers[0]
        if self._local_tracker is None:
            self._local_tracker = _build_tracker(tracker_cfg, self.fps_in)
        return self._local_tracker

    def _detect_and_track(self, roi_frame):
        """Run YOLO prediction (+ optional polygon/tile union) and lossless tracker matching."""
        tracker_cfg = str(getattr(self.a, "tracker", DEFAULT_TRACKER) or DEFAULT_TRACKER)
        if getattr(self.seg, "callbacks", None) is not None and callable(getattr(self.seg, "predict", None)):
            primary = self.poly_seg if (self.model_mode == "poly" and self.poly_seg is not None) else self.seg
            use_poly_ref = self.poly_seg if (self.hybrid and self.model_mode != "poly" and self.poly_seg is not None) else None
            use_tile = self.horizon_tile and roi_frame.shape[0] >= 180 and roi_frame.shape[1] >= 300

            r_prim = primary.predict(
                roi_frame,
                conf=self.a.conf,
                iou=self.a.iou,
                imgsz=self.a.imgsz,
                device=self.device,
                verbose=False,
                **self._fp_kw,
            )[0]

            if use_poly_ref is None and not use_tile:
                tracker = self._get_or_init_tracker(tracker_cfg)
                if r_prim.boxes is None or len(r_prim.boxes) == 0 or r_prim.masks is None:
                    if r_prim.boxes is not None:
                        tracker.update(r_prim.boxes.cpu().numpy(), roi_frame)
                    return np.empty((0, 4), dtype=int), np.empty((0,), dtype=float), [], []
                ids: list[int | None] = [None] * len(r_prim.boxes)
                tracks = tracker.update(r_prim.boxes.cpu().numpy(), roi_frame)
                if len(tracks):
                    for row in tracks:
                        det_idx = int(row[-1])
                        if 0 <= det_idx < len(ids):
                            ids[det_idx] = int(row[4])
                return (
                    r_prim.boxes.xyxy.cpu().numpy().astype(int),
                    r_prim.boxes.conf.cpu().numpy(),
                    r_prim.masks.xy,
                    ids,
                )

            import torch
            from ultralytics.engine.results import Boxes

            rh, rw = roi_frame.shape[:2]
            poly_dets: list[dict] = []
            if use_poly_ref is not None:
                p_conf = max(0.24, float(self.a.conf))
                r_poly = use_poly_ref.predict(
                    roi_frame, conf=p_conf, iou=self.a.iou, imgsz=640,
                    device=self.device, verbose=False, **self._fp_kw,
                )[0]
                poly_dets = _extract_ultralytics_dets(r_poly, min_conf=p_conf)

            tile_dets: list[dict] = []
            if use_tile:
                tx1, ty1 = int(rw * 0.12), int(rh * 0.05)
                tx2, ty2 = int(rw * 0.88), int(rh * 0.52)
                t_conf = max(0.22, float(self.a.conf) + 0.04)
                r_tile = primary.predict(
                    roi_frame[ty1:ty2, tx1:tx2], conf=t_conf, iou=0.50, imgsz=640,
                    device=self.device, verbose=False, **self._fp_kw,
                )[0]
                tile_dets = _extract_ultralytics_dets(r_tile, dx=tx1, dy=ty1, min_conf=t_conf)

            merged = _merge_hybrid_dets(poly_dets, _extract_ultralytics_dets(r_prim), tile_dets, (rw, rh))
            tracker = self._get_or_init_tracker(tracker_cfg)
            if not merged:
                empty = Boxes(torch.zeros((0, 6), dtype=torch.float32), orig_shape=(rh, rw))
                tracker.update(empty.cpu().numpy(), roi_frame)
                return np.empty((0, 4), dtype=int), np.empty((0,), dtype=float), [], []

            arr = np.array([[*d["box"], d["conf"], 0.0] for d in merged], dtype=np.float32)
            b_obj = Boxes(torch.from_numpy(arr), orig_shape=(rh, rw))
            tracks = tracker.update(b_obj.cpu().numpy(), roi_frame)
            ids = [None] * len(merged)
            if len(tracks):
                for row in tracks:
                    det_idx = int(row[-1])
                    if 0 <= det_idx < len(ids):
                        ids[det_idx] = int(row[4])
            xyxy = np.array([[int(round(v)) for v in d["box"]] for d in merged], dtype=int)
            confs = np.array([d["conf"] for d in merged], dtype=float)
            polys = [d["poly"] for d in merged]
            return xyxy, confs, polys, ids

        r = self.seg.track(
            roi_frame,
            persist=True,
            tracker=tracker_cfg,
            conf=self.a.conf,
            iou=self.a.iou,
            imgsz=self.a.imgsz,
            device=self.device,
            verbose=False,
            **self._fp_kw,
        )[0]
        if r.boxes is None or len(r.boxes) == 0 or r.masks is None:
            return np.empty((0, 4), dtype=int), np.empty((0,), dtype=float), [], []
        ids = r.boxes.id.cpu().numpy().astype(int).tolist() if r.boxes.id is not None else [None] * len(r.boxes)
        return r.boxes.xyxy.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy(), r.masks.xy, ids

    def step(self, frame, frame_idx, t_s):
        roi_frame = frame[self.y_top:self.y_bot, :] if (self.y_top > 0 or self.y_bot < self.H) else frame
        t0 = time.perf_counter()
        xyxy, confs, polys, ids = self._detect_and_track(roi_frame)
        self.model_ms = (time.perf_counter() - t0) * 1000.0
        self.model_times_ms.append(self.model_ms)

        out = frame.copy()
        overlay = frame.copy()
        labels = []
        self.last_step_detections = []
        frame_area = float(self.W * self.H)
        if len(xyxy) and polys:
            for box, cf, tid, poly in zip(xyxy, confs, ids, polys):
                if len(poly) < 3:
                    continue
                area = float(cv2.contourArea(poly.astype(np.float32))) / frame_area
                if area > self.max_area_ratio:
                    self.filtered_oversized += 1
                    continue
                if area < self.min_area_ratio:
                    self.filtered_tiny += 1
                    continue

                # Map coordinates from ROI back to full frame
                full_box = (
                    max(0, int(box[0])),
                    max(0, int(box[1]) + self.y_top),
                    min(self.W, int(box[2])),
                    min(self.H, int(box[3]) + self.y_top),
                )
                full_poly = poly.copy()
                full_poly[:, 1] += self.y_top
                bottom_xy = (float(np.mean(full_poly[:, 0])), float(np.max(full_poly[:, 1])))

                lvl = self._heuristic_level(area)
                if tid is not None:
                    tr = self.tracks.get(int(tid))
                    if tr is None:
                        tr = self.tracks[int(tid)] = Track(int(tid), frame_idx, t_s)
                        tr.lat, tr.lon = self._gps_at(t_s)
                    tr.last_frame, tr.last_t = frame_idx, float(t_s)
                    tr.n, tr.conf_sum = tr.n + 1, tr.conf_sum + float(cf)
                    if tr.best_bottom_xy is None or area >= tr.max_area:
                        tr.best_bottom_xy = bottom_xy
                    if self.cls is not None and (tr.n == 1 or tr.n % self.a.cls_every == 0):
                        level = self._classify(frame, full_box)
                        if level is not None:
                            tr.votes[level] += 1
                    if area >= tr.max_area:
                        tr.max_area = area
                        x1, y1, x2, y2 = full_box
                        c = frame[y1:y2, x1:x2]
                        tr.best_crop = c.copy() if c.size else tr.best_crop
                    lvl = self.level_of(tr)
                self.last_step_detections.append({
                    "track_id": int(tid) if tid is not None else None,
                    "conf": round(float(cf), 3),
                    "area_ratio": area,
                    "severity": SEV_NAMES[lvl],
                    "box": full_box,
                    "bottom_xy": bottom_xy,
                })
                col = SEV_COLORS[lvl]
                cv2.fillPoly(overlay, [full_poly.astype(np.int32)], col)
                cv2.polylines(out, [full_poly.astype(np.int32)], True, col, 2, cv2.LINE_AA)
                tag = f"#{tid} " if tid is not None else ""
                labels.append((full_box[0], full_box[1], f"{tag}{SEV_NAMES[lvl]} {cf:.2f}", col))

        out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
        if self.y_top > 0:
            cv2.line(out, (0, self.y_top), (self.W, self.y_top), (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(out, "Road ROI", (10, max(18, self.y_top - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
        for x, y, txt, col in labels:
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            y0 = max(th + 6, y)
            cv2.rectangle(out, (x, y0 - th - 6), (x + tw + 6, y0), col, -1)
            cv2.putText(out, txt, (x + 3, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def confirmed(self):
        return [t for t in self.tracks.values() if t.n >= self.a.min_frames]


def draw_hud(img, fps, system: PotholeSystem):
    conf = system.confirmed()
    lv = Counter(system.level_of(t) for t in conf)
    lines = [
        f"FPS {fps:5.1f}   model {system.model_ms:5.1f} ms",
        f"Potholes: {len(conf)}   high {lv[2]}  med {lv[1]}  low {lv[0]}",
    ]
    cv2.rectangle(img, (8, 8), (370, 12 + 24 * len(lines)), (0, 0, 0), -1)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (14, 28 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def write_reports(system: PotholeSystem, out_dir: Path, fps_in: float, wall_s: float, n_frames: int):
    crops = out_dir / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in sorted(system.confirmed(), key=lambda x: x.tid):
        lvl = system.level_of(t)
        mean_conf = t.conf_sum / max(t.n, 1)
        score = priority_score(lvl, t.max_area, mean_conf, system.exposure)
        crop_name = ""
        if t.best_crop is not None and t.best_crop.size:
            crop_name = f"pothole_{t.tid:04d}.jpg"
            cv2.imwrite(str(crops / crop_name), t.best_crop)
        rows.append({
            "track_id": t.tid,
            "first_frame": t.first_frame,
            "last_frame": t.last_frame,
            "first_time_s": round(t.first_t, 2),
            "frames_seen": t.n,
            "mean_conf": round(mean_conf, 3),
            "max_area_pct": round(100 * t.max_area, 2),
            "severity": SEV_NAMES[lvl],
            "severity_source": "classifier" if t.votes else "area_heuristic",
            "priority": score,
            "band": band(score),
            "lat": "" if t.lat is None else round(t.lat, 6),
            "lon": "" if t.lon is None else round(t.lon, 6),
            "crop": crop_name,
        })

    cols = list(rows[0].keys()) if rows else [
        "track_id", "first_frame", "last_frame", "first_time_s", "frames_seen",
        "mean_conf", "max_area_pct", "severity", "severity_source", "priority",
        "band", "lat", "lon", "crop",
    ]
    with open(out_dir / "detections.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    ranked = sorted(rows, key=lambda r: -r["priority"])
    with open(out_dir / "priority_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rank"] + cols)
        w.writeheader()
        for i, r in enumerate(ranked, 1):
            w.writerow({"rank": i, **r})

    # Export GeoJSON work-order layer when GPS coordinates are available
    geo_features = [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
            "properties": {"rank": i, **r},
        }
        for i, r in enumerate(ranked, 1)
        if r["lat"] != "" and r["lon"] != ""
    ]
    if geo_features:
        geojson = {"type": "FeatureCollection", "features": geo_features}
        (out_dir / "priority_report.geojson").write_text(json.dumps(geojson, indent=2))

    med_ms = round(statistics.median(system.model_times_ms), 2) if system.model_times_ms else 0.0
    summary = {
        "source": str(getattr(system.a, "source", "")),
        "weights": str(getattr(system.a, "weights", "")),
        "frames_processed": n_frames,
        "video_fps": round(fps_in, 2),
        "processing_fps": round(n_frames / max(wall_s, 1e-6), 1),
        "median_model_ms": med_ms,
        "unique_potholes": len(rows),
        "by_severity": dict(Counter(r["severity"] for r in rows)),
        "by_band": dict(Counter(r["band"] for r in rows)),
        "exposure_used": system.exposure,
        "roi_top": float(getattr(system.a, "roi_top", 0.0)),
        "max_area_ratio": system.max_area_ratio,
        "filtered_oversized": system.filtered_oversized,
        "filtered_tiny": system.filtered_tiny,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return ranked, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video path or webcam index (0)")
    ap.add_argument("--weights", default=str(ROOT / "weights" / "pothole_seg_best.pt"))
    ap.add_argument("--poly-weights", default=str(DEFAULT_POLY_WEIGHTS), help="optional pure-polygon model for tight contour ensemble")
    ap.add_argument("--severity-weights", default=str(ROOT / "weights" / "severity_best.pt"))
    ap.add_argument("--no-hybrid", action="store_true", help="disable dual-model polygon refinement")
    ap.add_argument("--horizon-tile", action="store_true", help="run extra zoomed scan on distant road band")
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--iou", type=float, default=0.55)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="0")
    ap.add_argument("--no-half", action="store_true", help="disable FP16 (default: FP16 on GPU)")
    ap.add_argument("--tracker", default=DEFAULT_TRACKER)
    ap.add_argument("--min-frames", type=int, default=2, help="a pothole counts only after N tracked frames")
    ap.add_argument("--cls-every", type=int, default=8, help="re-run severity classifier every N frames per pothole")
    ap.add_argument("--roi-top", type=float, default=0.0, help="fraction of frame top to skip (e.g. 0.15 for dashcam sky)")
    ap.add_argument("--roi-bottom", type=float, default=1.0, help="fraction of frame bottom to keep")
    ap.add_argument("--max-area-ratio", type=float, default=0.55, help="reject whole-frame false positives above this area fraction")
    ap.add_argument("--min-area-ratio", type=float, default=0.0001, help="reject tiny sliver detections below this area fraction")
    ap.add_argument("--area-thresholds", type=float, nargs=2, default=[0.08, 0.20], metavar=("LOW", "HIGH"),
                    help="fallback severity from mask/frame area ratio (tuned for close-range footage)")
    ap.add_argument("--road-class", default="arterial", choices=list(ROAD_EXPOSURE))
    ap.add_argument("--exposure", type=float, default=None, help="override road exposure 0-1")
    ap.add_argument("--gps-csv", default=None, help="CSV with columns time_s,lat,lon")
    ap.add_argument("--vid-stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--no-save", action="store_true", help="do not write annotated.mp4")
    ap.add_argument("--name", default="run")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    if not Path(args.weights).exists():
        raise SystemExit(f"Weights not found: {args.weights}\nTrain first (python src/train.py) or pass --weights.")
    cuda = torch.cuda.is_available() and str(args.device) != "cpu"
    device = device_arg(args.device) if cuda else "cpu"
    half = cuda and not args.no_half and not str(args.weights).endswith((".onnx", ".engine"))
    seg = YOLO(args.weights)
    poly_seg = YOLO(args.poly_weights) if (not args.no_hybrid and args.poly_weights and Path(args.poly_weights).exists()) else None
    cls = YOLO(args.severity_weights) if Path(args.severity_weights).exists() else None
    print(f"Device: {device} | half={half} | hybrid={'on' if poly_seg else 'off'} | severity: {'classifier' if cls else 'area heuristic (no severity_best.pt)'}")

    src = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {args.source}")
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    if not fps_in or math.isnan(fps_in) or fps_in <= 0:
        fps_in = 30.0
    out_dir = ROOT / "runs" / "infer" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None if args.no_save else cv2.VideoWriter(
        str(out_dir / "annotated.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_in / max(args.vid_stride, 1),
        (W, H),
    )

    system = PotholeSystem(seg, cls, args, (W, H), fps_in, half=half, device=device, poly_model=poly_seg)
    show, ema, idx, done = not args.no_show, 0.0, 0, 0
    t_start = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if (idx - 1) % args.vid_stride:
            continue
        tf = time.perf_counter()
        t_s = (idx - 1) / fps_in if not isinstance(src, int) else time.perf_counter() - t_start
        out = system.step(frame, idx - 1, t_s)
        dt = time.perf_counter() - tf
        ema = 1 / dt if ema == 0 else 0.9 * ema + 0.1 * (1 / dt)
        draw_hud(out, ema, system)
        if writer is not None:
            writer.write(out)
        done += 1
        if show:
            try:
                cv2.imshow("Pothole detection (q = quit, space = pause)", out)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord(" "):
                    cv2.waitKey(0)
            except cv2.error:
                print("No GUI available in this OpenCV build - continuing headless (use --no-show).")
                show = False
        if args.max_frames and done >= args.max_frames:
            break
    wall = time.perf_counter() - t_start
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    ranked, summary = write_reports(system, out_dir, fps_in, wall, done)
    print(f"\nProcessed {done} frames in {wall:.1f}s ({summary['processing_fps']} FPS). Unique potholes: {summary['unique_potholes']}")
    if summary["filtered_oversized"]:
        print(f"Filtered {summary['filtered_oversized']} oversized detections (> {system.max_area_ratio:.0%} frame area).")
    print(f"Severity: {summary['by_severity']}   Priority bands: {summary['by_band']}")
    for r in ranked[:10]:
        print(
            f"  #{r['track_id']:<4d} {r['band']}  score {r['priority']:5.1f}  {r['severity']:6s} "
            f"area {r['max_area_pct']:5.1f}%  t={r['first_time_s']}s"
        )
    print(f"\nResults in {out_dir}")


if __name__ == "__main__":
    main()
