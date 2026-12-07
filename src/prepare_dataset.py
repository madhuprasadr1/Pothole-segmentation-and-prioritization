"""Step 1: turn the raw PothRGBD folder into a leak-free YOLO segmentation dataset.

Why not a random split?  The frames were captured in bursts (many are only a few
seconds apart), so a random split puts near-identical images in train AND test and
inflates every metric.  Instead:

  * test  = a whole capture session (default: the 2025-02-27 session)
  * val   = every Nth *block* of consecutive frames of the remaining session
  * train = the rest, minus any frame within --buffer-sec of a val frame

Expected input  : data/raw/<anything>/{images,labels,depths}/
Produced output : data/processed/{images,labels,depth}/<split>/..., dataset.yaml, manifest.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
from collections import Counter
from pathlib import Path

from utils import ROOT, find_raw_root, parse_ts, ts_key


def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)  # hard link: no extra disk space (falls back to copy)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--test-session", default="20250227",
                    help="YYYYMMDD of the capture day held out as test ('' = carve test from blocks)")
    ap.add_argument("--block-size", type=int, default=25, help="consecutive frames per block")
    ap.add_argument("--val-every", type=int, default=6, help="every Nth block goes to validation")
    ap.add_argument("--buffer-sec", type=int, default=15,
                    help="drop train frames closer than this to any val frame")
    args = ap.parse_args()

    raw = find_raw_root(Path(args.raw))
    out = Path(args.out)
    img_dir, lab_dir, dep_dir = raw / "images", raw / "labels", raw / "depths"
    print(f"Raw dataset root: {raw}")

    items = []
    n_nodepth = 0
    for img in sorted(img_dir.iterdir()):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        key = ts_key(img.name)
        lab = lab_dir / (img.stem + ".txt")
        dep = dep_dir / f"{key}_depth.npy"
        if not dep.exists():
            dep = None
            n_nodepth += 1
        items.append({"img": img, "lab": lab if lab.exists() else None, "dep": dep,
                      "ts": parse_ts(img.name), "key": key})
    if not items:
        raise SystemExit("No images found. Did you copy the dataset into data/raw/ ?")
    items.sort(key=lambda d: d["ts"])
    print(f"Found {len(items)} images ({n_nodepth} without depth file).")

    # ---- split --------------------------------------------------------------------
    test, rest = [], []
    for it in items:
        (test if args.test_session and it["ts"].strftime("%Y%m%d") == args.test_session else rest).append(it)
    carve_test = not test
    if args.test_session and carve_test:
        print(f"!! No images from session {args.test_session}; carving test from blocks instead.")

    val, train = [], []
    for i, it in enumerate(rest):
        b = i // args.block_size
        if carve_test and b % args.val_every == 0:
            test.append(it)
        elif b % args.val_every == args.val_every // 2:
            val.append(it)
        else:
            train.append(it)
    # time buffer between train and val/test (only matters inside the same session)
    guard = [v["ts"] for v in val] + ([t["ts"] for t in test] if carve_test else [])
    before = len(train)
    train = [t for t in train if all(abs((t["ts"] - g).total_seconds()) > args.buffer_sec for g in guard)]
    print(f"Buffer removed {before - len(train)} train frames that were too close to val/test frames.")

    splits = {"train": train, "val": val, "test": test}

    # ---- write --------------------------------------------------------------------
    if out.exists():
        for sub in ("images", "labels", "depth"):
            shutil.rmtree(out / sub, ignore_errors=True)
    used = Counter()
    rows = []
    for split, lst in splits.items():
        for it in lst:
            used[it["key"]] += 1
            n_dup = used[it["key"]]
            stem = it["key"] if n_dup == 1 else f"{it['key']}_{n_dup}"
            link_or_copy(it["img"], out / "images" / split / f"{stem}{it['img'].suffix.lower()}")
            ldst = out / "labels" / split / f"{stem}.txt"
            ldst.parent.mkdir(parents=True, exist_ok=True)
            if it["lab"] is not None:
                shutil.copy2(it["lab"], ldst)
                n_inst = sum(1 for l in it["lab"].read_text().splitlines() if l.strip())
            else:
                ldst.write_text("")
                n_inst = 0
            if it["dep"] is not None:
                link_or_copy(it["dep"], out / "depth" / f"{stem}.npy")
            rows.append([stem, split, it["ts"].isoformat(), it["img"].name, n_inst, int(it["dep"] is not None)])

    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stem", "split", "timestamp", "original_name", "n_instances", "has_depth"])
        w.writerows(rows)

    yaml_text = (
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: pothole\n"
    )
    (out / "dataset.yaml").write_text(yaml_text)
    for c in out.rglob("*.cache"):
        c.unlink()

    print("\nSplit summary")
    for s, lst in splits.items():
        n_i = sum(r[4] for r in rows if r[1] == s)
        days = sorted({x["ts"].strftime("%Y-%m-%d") for x in lst})
        print(f"  {s:5s}: {len(lst):4d} images, {n_i:4d} potholes, sessions {days}")
    if val and train:
        gap = min(abs((t["ts"] - v["ts"]).total_seconds()) for t in train for v in val)
        print(f"  min time gap train<->val: {gap:.0f} s (leakage guard)")
    print(f"\nWrote {out/'dataset.yaml'}\nNext: python src/depth_analysis.py")


if __name__ == "__main__":
    main()
