"""Step 3: build an RGB-only severity classifier dataset.

Uses PothRGBD depth measurements as the primary teacher, and optionally adds
human-annotated Pascal VOC severity boxes (data/raw_severity_bbox/) plus
class balancing (--balance) for stronger cross-scene generalization.

Output: data/severity/{train,val,test}/{low,medium,high}/*.jpg
        data/severity/metadata.csv (links every crop to its measured ground-truth depth)
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from merge_datasets import _find_image_for_stem, parse_voc_xml_to_seg_lines
from utils import ROOT


def _extract_voc_crops(voc_root: Path, out: Path, margin: float, min_size: int, seed: int = 42) -> Counter:
    ann_dir = voc_root / "annotations"
    img_dir = voc_root / "images"
    cnt = Counter()
    if not ann_dir.is_dir() or not img_dir.is_dir():
        return cnt
    xmls = sorted(ann_dir.glob("*.xml"))
    random.Random(seed).shuffle(xmls)
    n = len(xmls)
    n_tr, n_va = int(0.75 * n), int(0.15 * n)
    splits = [("train", xmls[:n_tr]), ("val", xmls[n_tr:n_tr + n_va]), ("test", xmls[n_tr + n_va:])]
    for split, items in splits:
        for xp in items:
            fname, _, sev_boxes = parse_voc_xml_to_seg_lines(xp)
            if not sev_boxes:
                continue
            img_path = (img_dir / fname) if fname and (img_dir / fname).is_file() else _find_image_for_stem(img_dir, xp.stem)
            if img_path is None:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            for idx, (sev, (x1, y1, x2, y2)) in enumerate(sev_boxes):
                mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
                cx1, cy1, cx2, cy2 = max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)
                if cx2 - cx1 < min_size or cy2 - cy1 < min_size:
                    continue
                d = out / split / sev
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"voc_{xp.stem}_{idx}.jpg"), img[cy1:cy2, cx1:cx2])
                cnt[(split, sev)] += 1
    return cnt


def _balance_train_split(train_dir: Path, seed: int = 42) -> None:
    if not train_dir.is_dir():
        return
    per_cls = {}
    for cls_dir in sorted(train_dir.iterdir()):
        if cls_dir.is_dir():
            per_cls[cls_dir.name] = sorted(cls_dir.glob("*.jpg"))
    if not per_cls or min(len(v) for v in per_cls.values()) == 0:
        return
    target = min(len(v) for v in per_cls.values())
    rng = random.Random(seed)
    for cls_name, files in per_cls.items():
        if len(files) > target:
            keep = set(rng.sample(files, target))
            for f in files:
                if f not in keep:
                    f.unlink()
    print(f"Balanced train split to {target} crops per class.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--out", default=str(ROOT / "data" / "severity"))
    ap.add_argument("--voc", type=Path, default=None, help="Optional VOC severity_bbox folder to add extra crops")
    ap.add_argument("--balance", action="store_true", help="Downsample train split evenly across classes")
    ap.add_argument("--margin", type=float, default=0.25, help="extra context around the box (fraction)")
    ap.add_argument("--min-size", type=int, default=48)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    proc, out = Path(args.processed), Path(args.out)
    csv_path = proc / "pothole_measurements.csv"
    if not csv_path.exists():
        raise SystemExit("Run python src/depth_analysis.py first.")
    if out.exists():
        shutil.rmtree(out)

    cnt = Counter()
    meta_rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            img_path = next((proc / "images" / r["split"]).glob(r["stem"] + ".*"), None)
            if img_path is None:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            x1, y1, x2, y2 = (int(r[k]) for k in ("x1", "y1", "x2", "y2"))
            mx, my = int((x2 - x1) * args.margin), int((y2 - y1) * args.margin)
            x1, y1, x2, y2 = max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)
            if x2 - x1 < args.min_size or y2 - y1 < args.min_size:
                continue
            d = out / r["split"] / r["severity"]
            d.mkdir(parents=True, exist_ok=True)
            crop_name = f"{r['stem']}_{r['inst']}.jpg"
            crop_path = d / crop_name
            cv2.imwrite(str(crop_path), img[y1:y2, x1:x2])
            cnt[(r["split"], r["severity"])] += 1
            meta_rows.append({
                "split": r["split"],
                "severity": r["severity"],
                "filename": crop_name,
                "stem": r["stem"],
                "inst": r["inst"],
                "depth_p95_mm": r["depth_p95_mm"],
                "depth_mean_mm": r.get("depth_mean_mm", ""),
                "area_cm2": r.get("area_cm2", ""),
                "volume_cm3": r.get("volume_cm3", ""),
            })

    if args.voc:
        voc_cnt = _extract_voc_crops(args.voc, out, args.margin, args.min_size, seed=args.seed)
        cnt += voc_cnt
        print(f"Added VOC severity crops: {dict(voc_cnt)}")

    if args.balance:
        _balance_train_split(out / "train", seed=args.seed)

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metadata.csv", "w", newline="") as f:
        cols = ["split", "severity", "filename", "stem", "inst", "depth_p95_mm", "depth_mean_mm", "area_cm2", "volume_cm3"]
        w_ = csv.DictWriter(f, fieldnames=cols)
        w_.writeheader()
        w_.writerows(meta_rows)

    print("Crops per split/class:")
    for split in ("train", "val", "test"):
        sp_dir = out / split
        if not sp_dir.is_dir():
            continue
        for cls_dir in sorted(sp_dir.iterdir()):
            if cls_dir.is_dir():
                print(f"  {split:5s} {cls_dir.name:6s} {len(list(cls_dir.glob('*.jpg')))}")
    print(f"\nWrote {out} and {out / 'metadata.csv'}\nNext: python src/train_severity.py")


if __name__ == "__main__":
    main()
