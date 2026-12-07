"""Merge PothRGBD (leak-free split) + MWPD + optional VOC severity_bbox + optional negative frames.

Key improvements over naive merging:
  1. Preserves our leak-free PothRGBD split (2025-02-27 held out as test, 15s-buffered val/train).
  2. Converts 4-value YOLO bounding boxes (e.g. MWPD, VOC) into 4-point segmentation polygons
     (x1 y1 x2 y1 x2 y2 x1 y2) so YOLO26-seg trains cleanly on both polygon masks and box datasets
     without dropping box-only labels.
  3. Supports optional negative/background road images (data/raw_negatives/) with empty labels
     to suppress false positives on wet asphalt, dirt roads, and shadows.
  4. Writes data/combined/dataset.yaml plus data/combined/mwpd_eval.yaml for cross-dataset eval.
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from utils import ROOT

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VOC_SEVERITY_MAP = {
    "minor_pothole": "low",
    "medium_pothole": "medium",
    "major_pothole": "high",
}


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def bbox_line_to_seg_line(line: str, class_id: int = 0) -> str | None:
    """Convert a YOLO bbox line (cls cx cy w h) or polygon line into a valid YOLO-seg polygon line."""
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    if len(parts) >= 7:
        # Already a polygon (>= 3 xy pairs); normalize class_id to single class 0
        vals = parts[1:]
        if len(vals) % 2:
            vals = vals[:-1]
        return " ".join([str(class_id), *vals])
    cx, cy, bw, bh = (float(v) for v in parts[1:5])
    if bw <= 0 or bh <= 0:
        return None
    x1 = max(0.0, min(1.0, cx - bw / 2.0))
    y1 = max(0.0, min(1.0, cy - bh / 2.0))
    x2 = max(0.0, min(1.0, cx + bw / 2.0))
    y2 = max(0.0, min(1.0, cy + bh / 2.0))
    return f"{class_id} {x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}"


def convert_label_file_to_seg(src: Path, dst: Path) -> int:
    """Convert all annotations in a YOLO txt label file to YOLO-seg polygon lines."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        dst.write_text("")
        return 0
    out_lines = []
    for raw in src.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not raw.strip():
            continue
        seg = bbox_line_to_seg_line(raw, class_id=0)
        if seg is not None:
            out_lines.append(seg)
    dst.write_text("\n".join(out_lines) + ("\n" if out_lines else ""))
    return len(out_lines)


def find_mwpd_base(mwpd_root: Path) -> Path | None:
    if not mwpd_root.exists():
        return None
    candidates = [
        mwpd_root / "Multi-Weather Pothole Detection (MWPD)" / "MWPD",
        mwpd_root / "MWPD",
        mwpd_root,
    ]
    for sub in mwpd_root.rglob("*"):
        if sub.is_dir() and (sub / "train" / "images").is_dir() and (sub / "train" / "labels").is_dir():
            candidates.insert(0, sub)
            break
    for cand in candidates:
        if (cand / "train" / "images").is_dir() and (cand / "train" / "labels").is_dir():
            return cand
    return None


def parse_voc_xml_to_seg_lines(xml_path: Path) -> tuple[str | None, list[str], list[tuple[str, tuple[int, int, int, int]]]]:
    """Parse Pascal VOC XML into YOLO-seg polygon lines and optional severity bbox tuples."""
    root = ET.parse(str(xml_path)).getroot()
    fname = root.findtext("filename")
    w = int(root.findtext("./size/width", default="0"))
    h = int(root.findtext("./size/height", default="0"))
    if w <= 0 or h <= 0:
        return fname, [], []
    seg_lines = []
    sev_boxes = []
    for obj in root.findall("object"):
        cls_name = (obj.findtext("name") or "").strip()
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        x1 = max(0.0, min(float(w), float(bnd.findtext("xmin", "0"))))
        y1 = max(0.0, min(float(h), float(bnd.findtext("ymin", "0"))))
        x2 = max(0.0, min(float(w), float(bnd.findtext("xmax", "0"))))
        y2 = max(0.0, min(float(h), float(bnd.findtext("ymax", "0"))))
        if x2 <= x1 or y2 <= y1:
            continue
        nx1, ny1, nx2, ny2 = x1 / w, y1 / h, x2 / w, y2 / h
        seg_lines.append(f"0 {nx1:.6f} {ny1:.6f} {nx2:.6f} {ny1:.6f} {nx2:.6f} {ny2:.6f} {nx1:.6f} {ny2:.6f}")
        sev = VOC_SEVERITY_MAP.get(cls_name)
        if sev:
            sev_boxes.append((sev, (int(x1), int(y1), int(x2), int(y2))))
    return fname, seg_lines, sev_boxes


def _find_image_for_stem(img_dir: Path, stem: str) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
        cand = img_dir / f"{stem}{ext}"
        if cand.is_file():
            return cand
    for p in img_dir.glob(f"{stem}.*"):
        if p.suffix.lower() in IMAGE_EXTS:
            return p
    return None


def merge_datasets(
    pothrgbd_proc: Path,
    mwpd_root: Path,
    voc_root: Path,
    neg_root: Path,
    out_dir: Path,
    seed: int = 42,
    roboflow_seg_root: Path | None = None,
    polygons_only: bool = False,
) -> dict[str, Counter]:
    if not (pothrgbd_proc / "dataset.yaml").is_file():
        raise SystemExit(f"Processed PothRGBD not found at {pothrgbd_proc}. Run python src/prepare_dataset.py first.")

    if out_dir.exists():
        for sub in ("images", "labels"):
            shutil.rmtree(out_dir / sub, ignore_errors=True)

    counts = {s: Counter() for s in ("train", "val", "test")}

    # 1. Copy/link leak-free PothRGBD splits verbatim
    for split in ("train", "val", "test"):
        img_src = pothrgbd_proc / "images" / split
        lbl_src = pothrgbd_proc / "labels" / split
        if not img_src.is_dir():
            continue
        for img in sorted(img_src.iterdir()):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            stem = f"pothrgbd_{img.stem}"
            link_or_copy(img, out_dir / "images" / split / f"{stem}{img.suffix.lower()}")
            n_inst = convert_label_file_to_seg(lbl_src / f"{img.stem}.txt", out_dir / "labels" / split / f"{stem}.txt")
            counts[split]["pothrgbd_images"] += 1
            counts[split]["instances"] += n_inst

    # 2. Merge MWPD (train / valid -> val / test), converting boxes -> 4-point polygons
    mwpd_base = None if polygons_only else find_mwpd_base(mwpd_root)
    if mwpd_base is not None:
        print(f"Merging MWPD from {mwpd_base} ...")
        for split, mwpd_split in (("train", "train"), ("val", "valid"), ("test", "test")):
            m_imgs = mwpd_base / mwpd_split / "images"
            m_lbls = mwpd_base / mwpd_split / "labels"
            if not m_imgs.is_dir():
                continue
            for img in sorted(m_imgs.iterdir()):
                if img.suffix.lower() not in IMAGE_EXTS:
                    continue
                stem = f"mwpd_{img.stem}"
                link_or_copy(img, out_dir / "images" / split / f"{stem}{img.suffix.lower()}")
                n_inst = convert_label_file_to_seg(m_lbls / f"{img.stem}.txt", out_dir / "labels" / split / f"{stem}.txt")
                counts[split]["mwpd_images"] += 1
                counts[split]["instances"] += n_inst
    elif not polygons_only:
        print(f"MWPD not found under {mwpd_root} (skipping; see download_datasets.py).")

    # 3. Optional Pascal VOC severity_bbox dataset (split 75/15/10 deterministically)
    ann_dir = voc_root / "annotations"
    voc_imgs = voc_root / "images"
    if not polygons_only and ann_dir.is_dir() and voc_imgs.is_dir():
        print(f"Merging VOC severity_bbox from {voc_root} ...")
        xmls = sorted(ann_dir.glob("*.xml"))
        rng = random.Random(seed)
        rng.shuffle(xmls)
        n = len(xmls)
        n_tr, n_va = int(0.75 * n), int(0.15 * n)
        voc_splits = [("train", xmls[:n_tr]), ("val", xmls[n_tr:n_tr + n_va]), ("test", xmls[n_tr + n_va:])]
        for split, items in voc_splits:
            for xp in items:
                fname, seg_lines, _ = parse_voc_xml_to_seg_lines(xp)
                img = (voc_imgs / fname) if fname and (voc_imgs / fname).is_file() else _find_image_for_stem(voc_imgs, xp.stem)
                if img is None:
                    continue
                stem = f"voc_{xp.stem}"
                link_or_copy(img, out_dir / "images" / split / f"{stem}{img.suffix.lower()}")
                ldst = out_dir / "labels" / split / f"{stem}.txt"
                ldst.parent.mkdir(parents=True, exist_ok=True)
                ldst.write_text("\n".join(seg_lines) + ("\n" if seg_lines else ""))
                counts[split]["voc_images"] += 1
                counts[split]["instances"] += len(seg_lines)

    # 3b. Optional Roboflow polygon segmentation dataset (e.g. data/raw/Pothole_Image_Segmentation_Datasets)
    if roboflow_seg_root is not None:
        rf_base = find_mwpd_base(roboflow_seg_root)
        if rf_base is not None:
            print(f"Merging Roboflow polygon segmentation dataset from {rf_base} ...")
            for split, rf_split in (("train", "train"), ("val", "valid")):
                r_imgs = rf_base / rf_split / "images"
                r_lbls = rf_base / rf_split / "labels"
                if not r_imgs.is_dir():
                    continue
                for img in sorted(r_imgs.iterdir()):
                    if img.suffix.lower() not in IMAGE_EXTS:
                        continue
                    stem = f"rfseg_{img.stem}"
                    link_or_copy(img, out_dir / "images" / split / f"{stem}{img.suffix.lower()}")
                    n_inst = convert_label_file_to_seg(r_lbls / f"{img.stem}.txt", out_dir / "labels" / split / f"{stem}.txt")
                    counts[split]["roboflow_seg_images"] += 1
                    counts[split]["instances"] += n_inst

    # 4. Optional negative / smooth road background images (empty label files)
    if neg_root.is_dir():
        neg_imgs = sorted(p for p in neg_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if neg_imgs:
            print(f"Adding {len(neg_imgs)} negative background road images from {neg_root} ...")
            rng = random.Random(seed)
            rng.shuffle(neg_imgs)
            split_cut = int(0.85 * len(neg_imgs))
            for split, items in (("train", neg_imgs[:split_cut]), ("val", neg_imgs[split_cut:])):
                for idx, img in enumerate(items):
                    stem = f"neg_{idx:05d}_{img.stem}"
                    link_or_copy(img, out_dir / "images" / split / f"{stem}{img.suffix.lower()}")
                    ldst = out_dir / "labels" / split / f"{stem}.txt"
                    ldst.parent.mkdir(parents=True, exist_ok=True)
                    ldst.write_text("")
                    counts[split]["negative_images"] += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_text = (
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: pothole\n"
    )
    (out_dir / "dataset.yaml").write_text(yaml_text)
    if mwpd_base is not None:
        mwpd_yaml = (
            f"path: {mwpd_base.resolve().as_posix()}\n"
            "train: train/images\nval: valid/images\ntest: test/images\n"
            "names:\n  0: pothole\n"
        )
        (out_dir / "mwpd_dataset.yaml").write_text(mwpd_yaml)
    for c in out_dir.rglob("*.cache"):
        c.unlink()
    return counts


def _first_existing(candidates: list[Path]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pothrgbd", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--mwpd", type=Path, default=None, help="MWPD root (auto-detects data/raw/MWPD or data/raw_mwpd)")
    ap.add_argument("--voc", type=Path, default=None, help="VOC root (auto-detects data/raw/VOC dataset or data/raw_severity_bbox)")
    ap.add_argument("--roboflow-seg", type=Path, default=None, help="Roboflow YOLO-seg root (auto-detects data/raw/Pothole_Image_Segmentation_Datasets)")
    ap.add_argument("--polygons-only", action="store_true", help="Exclude bounding-box datasets (MWPD/VOC) for pure polygon mask sharpness")
    ap.add_argument("--negatives", type=Path, default=ROOT / "data" / "raw_negatives")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "combined")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    mwpd_dir = args.mwpd or _first_existing([ROOT / "data" / "raw" / "MWPD", ROOT / "data" / "raw_mwpd"])
    voc_dir = args.voc or _first_existing([ROOT / "data" / "raw" / "VOC dataset", ROOT / "data" / "raw_severity_bbox"])
    rf_seg_dir = args.roboflow_seg or _first_existing([ROOT / "data" / "raw" / "Pothole_Image_Segmentation_Datasets"])

    counts = merge_datasets(
        args.pothrgbd, mwpd_dir, voc_dir, args.negatives, args.out,
        seed=args.seed, roboflow_seg_root=rf_seg_dir, polygons_only=args.polygons_only,
    )
    print("\nCombined Dataset Summary:")
    for split in ("train", "val", "test"):
        c = counts[split]
        total_imgs = c["pothrgbd_images"] + c["mwpd_images"] + c["voc_images"] + c["roboflow_seg_images"] + c["negative_images"]
        print(f"  {split:5s}: {total_imgs:4d} images | {c['instances']:4d} potholes | breakdown={dict(c)}")
    print(f"\nWrote {args.out / 'dataset.yaml'}")
    print("Next: python src/train.py --data data/combined/dataset.yaml --model yolo26s-seg.pt --scale 0.8")


if __name__ == "__main__":
    main()
