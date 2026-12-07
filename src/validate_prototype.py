"""Prototype end-to-end corridor simulation using held-out TEST session frames.

Validates tracking continuity (duplicate ID rate), severity voting, GPS tagging,
and priority ranking agreement (Spearman rho and top-k overlap) against measured
ground-truth depths without touching training or validation splits.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from evaluate_severity import spearman_rank_corr
from infer_video import DEFAULT_TRACKER, PotholeSystem, draw_hud, write_reports
from priority import ROAD_EXPOSURE, priority_score
from utils import ROOT, SEV_LEVEL, device_arg


def _select_test_potholes(measurements_csv: Path, images_dir: Path, n_per_class: int = 4):
    """Pick clean, single-pothole held-out test images evenly across severity levels."""
    with open(measurements_csv, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test" and int(r.get("shape_match", 1)) == 1]

    # Count instances per stem so each selected tile has an unambiguous single pothole
    stem_counts: dict[str, int] = {}
    for r in rows:
        stem_counts[r["stem"]] = stem_counts.get(r["stem"], 0) + 1

    by_sev: dict[str, list[dict]] = {"low": [], "medium": [], "high": []}
    for r in rows:
        if stem_counts[r["stem"]] != 1:
            continue
        if float(r["coverage"]) < 0.90 or float(r["plane_rmse_mm"]) > 10.0:
            continue
        # Ensure pothole fits cleanly inside frame with borders so sliding entry/exit works
        x1, y1, x2, y2 = int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])
        if y1 < 25 or y2 > 455:
            continue
        img_path = next(images_dir.glob(r["stem"] + ".*"), None)
        if img_path is None:
            continue
        r["img_path"] = str(img_path)
        by_sev[r["severity"]].append(r)

    selected = []
    for sev in ("low", "medium", "high"):
        cands = sorted(by_sev[sev], key=lambda x: float(x["depth_p95_mm"]))
        if not cands:
            continue
        idxs = np.linspace(0, len(cands) - 1, min(n_per_class, len(cands)), dtype=int)
        for idx in idxs:
            selected.append(cands[int(idx)])
    # Interleave classes along the corridor so high/medium/low appear in realistic sequence
    ordered = []
    buckets = {s: [x for x in selected if x["severity"] == s] for s in ("high", "low", "medium")}
    while any(buckets.values()):
        for s in ("high", "low", "medium"):
            if buckets[s]:
                ordered.append(buckets[s].pop(0))
    return ordered


def _build_corridor_video(selected: list[dict], out_dir: Path, step_px: int = 24, fps: float = 25.0):
    """Stitch held-out frames with blended transitions and pan a 640x480 viewport."""
    W, H = 640, 480
    pad_h = 80
    tiles = []
    gt_records = []
    y_cursor = H  # top black/asphalt buffer so first pothole enters smoothly

    # Neutral asphalt-textured buffer built from top/bottom strips
    first_img = cv2.resize(cv2.imread(selected[0]["img_path"]), (W, H))
    lead_strip = cv2.flip(first_img[:H, :], 0)
    tiles.append(lead_strip)

    for idx, item in enumerate(selected):
        img = cv2.resize(cv2.imread(item["img_path"]), (W, H))
        # Blend a small spacer between tiles to prevent harsh horizontal seams
        spacer = cv2.GaussianBlur(
            np.vstack([img[:pad_h // 2, :], img[H - pad_h // 2:, :]]),
            (15, 15),
            0,
        )
        y_start_tile = y_cursor
        gt_y1 = y_start_tile + int(item["y1"])
        gt_y2 = y_start_tile + int(item["y2"])
        gt_records.append({
            "gt_id": idx + 1,
            "stem": item["stem"],
            "severity": item["severity"],
            "depth_p95_mm": float(item["depth_p95_mm"]),
            "mask_frac": float(item["mask_frac"]),
            "x1": int(item["x1"]),
            "x2": int(item["x2"]),
            "strip_y1": gt_y1,
            "strip_y2": gt_y2,
        })
        tiles.append(img)
        tiles.append(spacer)
        y_cursor += H + pad_h

    tail_img = cv2.resize(cv2.imread(selected[-1]["img_path"]), (W, H))
    tiles.append(cv2.flip(tail_img, 0))
    strip = np.vstack(tiles)

    vid_path = out_dir / "sim_corridor.mp4"
    gps_path = out_dir / "sim_gps.csv"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    max_y = strip.shape[0] - H
    y_positions = list(range(0, max_y + 1, step_px))
    # Pan upwards through strip (top -> bottom in strip = road approaching camera top-to-bottom)
    gps_rows = []
    base_lat, base_lon = 12.971600, 77.594600
    for f_idx, y_off in enumerate(y_positions):
        frame = strip[y_off: y_off + H, :]
        writer.write(frame)
        t_s = f_idx / fps
        # ~3 m/s corridor advance along north-east road segment
        lat = base_lat + (f_idx * 0.000003)
        lon = base_lon + (f_idx * 0.000002)
        gps_rows.append((round(t_s, 3), round(lat, 6), round(lon, 6)))
    writer.release()

    with open(gps_path, "w", newline="") as f:
        w_ = csv.writer(f)
        w_.writerow(["time_s", "lat", "lon"])
        w_.writerows(gps_rows)

    for rec in gt_records:
        # Visible frames when pothole center is cleanly inside [40, H-40]
        cy_mid = 0.5 * (rec["strip_y1"] + rec["strip_y2"])
        vis_frames = [i for i, y_off in enumerate(y_positions) if 20 <= (cy_mid - y_off) <= H - 20]
        rec["first_frame"] = min(vis_frames) if vis_frames else 0
        rec["last_frame"] = max(vis_frames) if vis_frames else 0
        rec["mid_t_s"] = (0.5 * (rec["first_frame"] + rec["last_frame"])) / fps
    return vid_path, gps_path, gt_records, len(y_positions)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default=str(ROOT / "weights" / "pothole_seg_best.pt"))
    ap.add_argument("--severity-weights", default=str(ROOT / "weights" / "severity_best.pt"))
    ap.add_argument("--measurements", default=str(ROOT / "data" / "processed" / "pothole_measurements.csv"))
    ap.add_argument("--test-images", default=str(ROOT / "data" / "processed" / "images" / "test"))
    ap.add_argument("--n-per-class", type=int, default=4)
    ap.add_argument("--road-class", default="arterial", choices=list(ROAD_EXPOSURE))
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="prototype_sim")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    out_dir = ROOT / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = _select_test_potholes(Path(args.measurements), Path(args.test_images), args.n_per_class)
    if len(selected) < 3:
        raise SystemExit("Not enough clean single-pothole held-out test images found.")

    vid_path, gps_path, gt_records, n_frames = _build_corridor_video(selected, out_dir)

    cuda = torch.cuda.is_available() and str(args.device) != "cpu"
    device = device_arg(args.device) if cuda else "cpu"
    half = cuda and not str(args.weights).endswith((".onnx", ".engine"))
    seg = YOLO(args.weights)
    cls = YOLO(args.severity_weights) if Path(args.severity_weights).exists() else None

    infer_args = argparse.Namespace(
        source=str(vid_path),
        weights=args.weights,
        severity_weights=args.severity_weights,
        conf=0.22,
        iou=0.55,
        imgsz=640,
        device=args.device,
        tracker=DEFAULT_TRACKER,
        min_frames=2,
        cls_every=6,
        roi_top=0.0,
        roi_bottom=1.0,
        max_area_ratio=0.60,
        min_area_ratio=0.001,
        area_thresholds=[0.08, 0.20],
        road_class=args.road_class,
        exposure=None,
        gps_csv=str(gps_path),
    )

    cap = cv2.VideoCapture(str(vid_path))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (W, H))

    system = PotholeSystem(seg, cls, infer_args, (W, H), fps_in, half=half, device=device)
    t_start = time.perf_counter()
    idx = 0
    ema = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        tf = time.perf_counter()
        out = system.step(frame, idx, idx / fps_in)
        dt = time.perf_counter() - tf
        ema = 1 / dt if ema == 0 else 0.9 * ema + 0.1 * (1 / dt)
        draw_hud(out, ema, system)
        writer.write(out)
        idx += 1
    wall = time.perf_counter() - t_start
    cap.release()
    writer.release()

    ranked, summary = write_reports(system, out_dir, fps_in, wall, idx)

    # Match confirmed tracks to ground-truth corridor intervals
    confirmed = sorted(system.confirmed(), key=lambda t: t.first_frame)
    gt_matches: dict[int, list] = {g["gt_id"]: [] for g in gt_records}
    unmatched_tracks = []
    for tr in confirmed:
        best_gt, best_ov = None, 0
        for g in gt_records:
            ov = max(0, min(tr.last_frame, g["last_frame"]) - max(tr.first_frame, g["first_frame"]) + 1)
            if ov > best_ov:
                best_ov = ov
                best_gt = g
        if best_gt is not None and best_ov >= 2:
            gt_matches[best_gt["gt_id"]].append(tr)
        else:
            unmatched_tracks.append(tr)

    detected_gt = [g for g in gt_records if gt_matches[g["gt_id"]]]
    total_matched_tracks = sum(len(gt_matches[g["gt_id"]]) for g in detected_gt)
    dup_rate = (total_matched_tracks / len(detected_gt)) if detected_gt else 0.0

    # Compare predicted vs GT priority scores for matched potholes
    gt_scores, pred_scores = [], []
    sev_exact = 0
    sev_within1 = 0
    exposure = ROAD_EXPOSURE[args.road_class]
    for g in detected_gt:
        # Take longest track if a GT pothole split across >1 ID
        tr = max(gt_matches[g["gt_id"]], key=lambda x: x.n)
        pred_lvl = system.level_of(tr)
        gt_lvl = SEV_LEVEL[g["severity"]]
        if pred_lvl == gt_lvl:
            sev_exact += 1
        if abs(pred_lvl - gt_lvl) <= 1:
            sev_within1 += 1
        gt_scores.append(priority_score(gt_lvl, g["mask_frac"], 0.95, exposure))
        pred_scores.append(priority_score(pred_lvl, tr.max_area, tr.conf_sum / max(tr.n, 1), exposure))

    priority_spearman = spearman_rank_corr(pred_scores, gt_scores) if len(gt_scores) >= 2 else 0.0
    # Top-k P1/high-priority overlap (k = ceil(n/3))
    k = max(1, math.ceil(len(detected_gt) / 3))
    gt_top_k = {i for i, _ in sorted(enumerate(gt_scores), key=lambda x: -x[1])[:k]}
    pred_top_k = {i for i, _ in sorted(enumerate(pred_scores), key=lambda x: -x[1])[:k]}
    top_k_overlap = len(gt_top_k & pred_top_k) / k if k else 0.0

    val_report = {
        "ground_truth_potholes": len(gt_records),
        "detected_potholes": len(detected_gt),
        "pothole_recall": round(len(detected_gt) / len(gt_records), 4),
        "confirmed_tracks_total": len(confirmed),
        "duplicate_ids_per_pothole": round(dup_rate, 3),
        "duplicate_extra_rate": round(max(0.0, dup_rate - 1.0), 4),
        "false_alarm_tracks": len(unmatched_tracks),
        "severity_exact_acc": round(sev_exact / max(len(detected_gt), 1), 4),
        "severity_within_one_acc": round(sev_within1 / max(len(detected_gt), 1), 4),
        "priority_spearman": round(priority_spearman, 4),
        "priority_top_k": k,
        "priority_top_k_overlap": round(top_k_overlap, 4),
        "processing_fps": summary["processing_fps"],
        "median_model_ms": summary["median_model_ms"],
    }
    (out_dir / "validation_report.json").write_text(json.dumps(val_report, indent=2))
    print(json.dumps(val_report, indent=2))
    print(f"\nPrototype simulation outputs saved in {out_dir}")


if __name__ == "__main__":
    main()
