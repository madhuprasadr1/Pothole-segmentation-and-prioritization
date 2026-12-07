"""Step 2: measure every labelled pothole with the depth maps (ground-truth severity).

For each pothole polygon:
  1. fit a 3D metric plane to the surrounding road surface in a ring around the pothole
     (using camera intrinsics and iterative outlier rejection / IRLS),
  2. depth   = perpendicular distance of the pothole floor behind the fitted road plane (mm),
  3. area    = pothole footprint projected onto the road plane (cm^2),
  4. volume  = integral of perpendicular depth over the footprint (cm^3),
  5. severity class (low / medium / high) from depth, filtered by quality gates.

Outputs (data/processed/): pothole_measurements.csv, severity_thresholds.json,
                           depth_summary.png

IMPORTANT assumptions:
  * depth values are in millimetres (Intel RealSense default: 1 raw unit = 1 mm)
  * uint16 sentinel values (0 and 65535) and readings outside [min_depth_mm, max_depth_mm]
    are treated as invalid sensor/background points
  * focal length defaults to --hfov-deg (65 deg) unless --fx/--fy are passed
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from utils import ROOT, SEV_NAMES, read_polygons


def fit_plane(xs, ys, z, iters=3, k=2.5):
    """Fit z = a*x + b*y + c via IRLS (kept for 2D/pixel-space compatibility)."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if len(z) < 3:
        raise ValueError("Need at least 3 points to fit a plane.")
    A = np.c_[xs, ys, np.ones_like(xs)]
    keep = np.ones(len(z), dtype=bool)
    coef = np.zeros(3, dtype=np.float64)
    for _ in range(iters):
        coef, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        res = z - A @ coef
        sd = max(float(res[keep].std()), 1.0)
        new_keep = np.abs(res) < k * sd
        if int(new_keep.sum()) < min(100, len(z)):
            break
        keep = new_keep
    rmse = float(np.sqrt(np.mean((z[keep] - A[keep] @ coef) ** 2)))
    return coef, rmse


def fit_plane_3d(xs, ys, z, fx: float, fy: float, cx: float, cy: float, iters=4, k=2.5):
    """Fit Z = a*X + b*Y + c in 3D camera coordinates with perpendicular IRLS residuals."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if len(z) < 3:
        raise ValueError("Need at least 3 points to fit a 3D plane.")
    X = (xs - cx) * z / fx
    Y = (ys - cy) * z / fy
    A = np.c_[X, Y, np.ones_like(X)]
    keep = np.ones(len(z), dtype=bool)
    coef = np.zeros(3, dtype=np.float64)
    norm = 1.0
    for _ in range(iters):
        coef, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        norm = math.sqrt(float(coef[0] ** 2 + coef[1] ** 2 + 1.0))
        res = (z - A @ coef) / norm
        sd = max(float(res[keep].std()), 1.0)
        new_keep = np.abs(res) < k * sd
        if int(new_keep.sum()) < min(100, len(z)):
            break
        keep = new_keep
    norm = math.sqrt(float(coef[0] ** 2 + coef[1] ** 2 + 1.0))
    perp_res = (z[keep] - A[keep] @ coef) / norm
    rmse = float(np.sqrt(np.mean(perp_res ** 2)))
    return coef, norm, rmse


def analyse(
    depth_mm,
    mask,
    other_masks,
    fx,
    fy,
    ring_px,
    gap_px,
    min_depth_mm=200.0,
    max_depth_mm=4000.0,
):
    """Measure one pothole mask against a surrounding 3D fitted road plane."""
    h, w = mask.shape
    cx, cy = w / 2.0, h / 2.0
    valid = (depth_mm >= min_depth_mm) & (depth_mm <= max_depth_mm) & np.isfinite(depth_mm)
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (gap_px + ring_px) + 1,) * 2)
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap_px + 1,) * 2)
    ring = cv2.subtract(cv2.dilate(mask, k_out), cv2.dilate(mask, k_in))
    ref = (ring > 0) & valid & (other_masks == 0)
    inside = (mask > 0) & valid
    if int(ref.sum()) < 300 or int(inside.sum()) < 50:
        return None

    ys, xs = np.nonzero(ref)
    coef, norm, rmse = fit_plane_3d(xs, ys, depth_mm[ys, xs], fx=fx, fy=fy, cx=cx, cy=cy)
    if coef[2] <= 0:
        return None
    tilt_deg = math.degrees(math.acos(min(1.0, 1.0 / norm)))

    iy, ix = np.nonzero(inside)
    zm = depth_mm[iy, ix].astype(np.float64)
    u = (ix - cx) / fx
    v = (iy - cy) / fy
    # Perpendicular distance behind plane Z = a*X + b*Y + c along normal (-a, -b, 1)/norm
    res = (zm - (coef[0] * u * zm + coef[1] * v * zm + coef[2])) / norm
    pos = np.clip(res, 0.0, None)

    # Intersect each pixel ray (u, v, 1) with fitted plane for surface footprint area
    ray_dot = np.maximum(1.0 - coef[0] * u - coef[1] * v, 0.2)
    z_plane = np.clip(coef[2] / ray_dot, min_depth_mm, max_depth_mm)
    foot = (z_plane / fx) * (z_plane / fy) * (norm / ray_dot)

    mask_pixels = max(int((mask > 0).sum()), 1)
    coverage = float(inside.sum()) / mask_pixels
    scale = 1.0 / coverage
    return {
        "depth_p95_mm": float(np.percentile(res, 95)),
        "depth_mean_mm": float(pos.mean()),
        "area_cm2": float(foot.sum() * scale / 100.0),
        "volume_cm3": float((pos * foot).sum() * scale / 1000.0),
        "coverage": coverage,
        "plane_rmse_mm": rmse,
        "tilt_deg": float(tilt_deg),
        "z_ref_mm": float(np.median(z_plane)),
    }


def _save_summary_plot(rows: list[dict], t1: float, t2: float, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.array([r["depth_p95_mm"] for r in rows], dtype=float)
    a = np.array([r["area_cm2"] for r in rows], dtype=float)
    rmse = np.array([r["plane_rmse_mm"] for r in rows], dtype=float)
    sevs = [r["severity"] for r in rows]

    # Cap histogram/scatter view at 99th percentile (+margin) so rare deep sinkholes don't squash distribution
    d_cap = float(max(120.0, min(d.max(), np.percentile(d, 99) * 1.15)))
    a_cap = float(max(500.0, min(a.max(), np.percentile(a, 99) * 1.15)))
    d_clip = np.clip(d, 0, d_cap)
    n_over = int((d > d_cap).sum())

    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # 1. Depth histogram with severity thresholds
    ax[0].axvspan(0, t1, color="#50c878", alpha=0.12, label=f"Low (<{t1:.1f} mm)")
    ax[0].axvspan(t1, t2, color="#ffa500", alpha=0.12, label=f"Medium ({t1:.1f}-{t2:.1f} mm)")
    ax[0].axvspan(t2, d_cap, color="#e63946", alpha=0.12, label=f"High (>={t2:.1f} mm)")
    ax[0].hist(d_clip, bins=36, range=(0, d_cap), color="#3b5998", edgecolor="white", linewidth=0.5)
    ax[0].axvline(t1, ls="--", c="#222222", lw=1.3)
    ax[0].axvline(t2, ls="--", c="#222222", lw=1.3)
    ax[0].axvline(float(np.median(d)), ls=":", c="#111111", lw=1.4, label=f"Median ({np.median(d):.1f} mm)")
    ax[0].set_xlabel("Depth p95 (mm)")
    ax[0].set_ylabel("Pothole count")
    title0 = f"Depth distribution (n={len(d)})" + (f" [{n_over} > {d_cap:.0f}mm clipped]" if n_over else "")
    ax[0].set_title(title0)
    ax[0].legend(fontsize=8, loc="upper right")

    # 2. Area vs Depth colored by severity
    cmap = {"low": "#2a9d8f", "medium": "#f4a261", "high": "#e63946"}
    for name in SEV_NAMES:
        idx = [i for i, s in enumerate(sevs) if s == name]
        if idx:
            ax[1].scatter(a[idx], d[idx], s=14, alpha=0.65, c=cmap[name], label=f"{name} ({len(idx)})")
    ax[1].axhline(t1, ls="--", c="#444444", lw=1.0)
    ax[1].axhline(t2, ls="--", c="#444444", lw=1.0)
    ax[1].set_xlim(0, a_cap)
    ax[1].set_ylim(0, d_cap)
    ax[1].set_xlabel("Footprint area (cm^2)")
    ax[1].set_ylabel("Depth p95 (mm)")
    ax[1].set_title("Footprint area vs depth")
    ax[1].legend(fontsize=8)

    # 3. Road-plane fit RMSE (sensor noise floor check)
    ax[2].hist(rmse, bins=30, color="#6c757d", edgecolor="white", linewidth=0.5)
    ax[2].axvline(float(np.median(rmse)), ls="--", c="#d62828", lw=1.4, label=f"Median {np.median(rmse):.1f} mm")
    ax[2].set_xlabel("Road-plane fit RMSE (mm)")
    ax[2].set_ylabel("Pothole count")
    ax[2].set_title("3D road-plane noise floor")
    ax[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--mm-per-unit", type=float, default=1.0, help="millimetres per raw depth unit")
    ap.add_argument("--hfov-deg", type=float, default=65.0, help="horizontal FOV used if --fx not given")
    ap.add_argument("--fx", type=float, default=None)
    ap.add_argument("--fy", type=float, default=None)
    ap.add_argument("--ring-px", type=int, default=30)
    ap.add_argument("--gap-px", type=int, default=6)
    ap.add_argument("--min-depth-mm", type=float, default=200.0)
    ap.add_argument("--max-depth-mm", type=float, default=4000.0)
    ap.add_argument("--min-coverage", type=float, default=0.50, help="min valid depth fraction inside pothole mask")
    ap.add_argument("--max-rmse-mm", type=float, default=25.0, help="max road-plane fit RMSE (mm)")
    ap.add_argument("--max-z-ref-mm", type=float, default=3500.0, help="max plausible camera-to-road distance (mm)")
    ap.add_argument("--max-tilt-deg", type=float, default=45.0, help="max plausible camera tilt angle (deg)")
    ap.add_argument("--mode", choices=["quantile", "fixed"], default="quantile",
                    help="quantile: tertiles of TRAIN depths (relative classes); fixed: use --fixed mm")
    ap.add_argument("--fixed", type=float, nargs=2, default=[25.0, 50.0], metavar=("LOW_MAX", "MED_MAX"))
    args = ap.parse_args()

    proc = Path(args.processed)
    with open(proc / "manifest.csv", newline="") as f:
        man = list(csv.DictReader(f))

    rows = []
    skip_reasons = Counter()
    for m in man:
        stem, split = m["stem"], m["split"]
        dpath = proc / "depth" / f"{stem}.npy"
        ipath = next((p for p in (proc / "images" / split).glob(stem + ".*")), None)
        if not dpath.exists() or ipath is None:
            skip_reasons["missing_file"] += 1
            continue
        img = cv2.imread(str(ipath))
        if img is None:
            skip_reasons["unreadable_image"] += 1
            continue
        ih, iw = img.shape[:2]

        raw_depth = np.load(dpath).astype(np.float32)
        # Filter uint16 saturation sentinel (65535) before scaling
        raw_depth[raw_depth >= 65535] = 0.0
        depth = raw_depth * args.mm_per_unit
        dh, dw = depth.shape
        fx = args.fx or (dw / 2.0) / math.tan(math.radians(args.hfov_deg) / 2.0)
        fy = args.fy or fx

        # Decode polygons in RGB image coords for exact crop boxes, and scale to depth coords for measurement
        polys_img = read_polygons(proc / "labels" / split / f"{stem}.txt", iw, ih)
        sx, sy = dw / float(iw), dh / float(ih)
        shape_match = int((ih, iw) == (dh, dw))

        depth_masks = []
        img_boxes = []
        for _, pts_img in polys_img:
            mk_d = np.zeros((dh, dw), np.uint8)
            pts_d = pts_img * [sx, sy]
            cv2.fillPoly(mk_d, [pts_d.astype(np.int32)], 1)
            depth_masks.append(mk_d)

            x1 = max(0, min(iw - 1, int(np.floor(pts_img[:, 0].min()))))
            y1 = max(0, min(ih - 1, int(np.floor(pts_img[:, 1].min()))))
            x2 = max(x1 + 1, min(iw, int(np.ceil(pts_img[:, 0].max()))))
            y2 = max(y1 + 1, min(ih, int(np.ceil(pts_img[:, 1].max()))))
            img_boxes.append((x1, y1, x2, y2))

        for i, mk in enumerate(depth_masks):
            others = np.zeros_like(mk)
            for j, o in enumerate(depth_masks):
                if j != i:
                    others |= o
            r = analyse(
                depth,
                mk,
                others,
                fx,
                fy,
                args.ring_px,
                args.gap_px,
                min_depth_mm=args.min_depth_mm,
                max_depth_mm=args.max_depth_mm,
            )
            if r is None:
                skip_reasons["insufficient_valid_depth"] += 1
                continue
            if r["coverage"] < args.min_coverage:
                skip_reasons["low_coverage"] += 1
                continue
            if r["plane_rmse_mm"] > args.max_rmse_mm:
                skip_reasons["high_plane_rmse"] += 1
                continue
            if r["z_ref_mm"] > args.max_z_ref_mm or r["tilt_deg"] > args.max_tilt_deg:
                skip_reasons["extreme_pose_or_range"] += 1
                continue
            if r["depth_p95_mm"] <= 0.0:
                skip_reasons["non_positive_depth"] += 1
                continue

            x1, y1, x2, y2 = img_boxes[i]
            r.update(
                stem=stem,
                split=split,
                inst=i,
                shape_match=shape_match,
                mask_frac=float(mk.mean()),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            )
            rows.append(r)

    if not rows:
        raise SystemExit("No measurable potholes after quality filtering. Check data/processed/depth.")

    train_d = np.array([r["depth_p95_mm"] for r in rows if r["split"] == "train"])
    if len(train_d) == 0:
        raise SystemExit("No valid training potholes found to derive severity thresholds.")
    if args.mode == "quantile":
        t1, t2 = (float(np.percentile(train_d, q)) for q in (33.3, 66.7))
    else:
        t1, t2 = args.fixed
    for r in rows:
        d_val = r["depth_p95_mm"]
        r["severity"] = SEV_NAMES[0 if d_val < t1 else 1 if d_val < t2 else 2]

    cols = [
        "stem", "split", "inst", "severity", "depth_p95_mm", "depth_mean_mm",
        "area_cm2", "volume_cm3", "mask_frac", "coverage", "plane_rmse_mm",
        "tilt_deg", "z_ref_mm", "shape_match", "x1", "y1", "x2", "y2",
    ]
    with open(proc / "pothole_measurements.csv", "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=cols)
        w_.writeheader()
        for r in rows:
            w_.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in cols})

    with open(proc / "severity_thresholds.json", "w") as f:
        json.dump(
            {
                "mode": args.mode,
                "low_max_mm": round(t1, 3),
                "medium_max_mm": round(t2, 3),
                "quality_gates": {
                    "min_depth_mm": args.min_depth_mm,
                    "max_depth_mm": args.max_depth_mm,
                    "min_coverage": args.min_coverage,
                    "max_rmse_mm": args.max_rmse_mm,
                    "max_z_ref_mm": args.max_z_ref_mm,
                },
                "note": "3D normal-plane depth_p95_mm thresholds; quantile mode = tertiles from train split",
            },
            f,
            indent=2,
        )

    d = np.array([r["depth_p95_mm"] for r in rows])
    a = np.array([r["area_cm2"] for r in rows])
    skipped = sum(skip_reasons.values())
    print(f"Measured {len(rows)} clean potholes (filtered {skipped}: {dict(skip_reasons)}).")
    print(f"Depth p95 (mm): median {np.median(d):.1f}, p10 {np.percentile(d,10):.1f}, p90 {np.percentile(d,90):.1f}, max {d.max():.1f}")
    print(f"Area (cm^2)   : median {np.median(a):.0f}, p10 {np.percentile(a,10):.0f}, p90 {np.percentile(a,90):.0f}")
    print(f"3D plane RMSE : median {np.median([r['plane_rmse_mm'] for r in rows]):.1f} mm  (sensor noise floor)")
    print(f"Severity thresholds ({args.mode}): low < {t1:.1f} mm <= medium < {t2:.1f} mm <= high")
    for s in SEV_NAMES:
        print(f"  {s:6s}: {sum(r['severity']==s for r in rows)}")

    try:
        _save_summary_plot(rows, t1, t2, proc / "depth_summary.png")
        print(f"Saved {proc / 'depth_summary.png'}")
    except Exception as e:  # noqa: BLE001
        print("Plot skipped:", e)
    print("Next (severity classifier): python src/make_severity_dataset.py")
    print("Next (segmentation): python src/train.py")


if __name__ == "__main__":
    main()
