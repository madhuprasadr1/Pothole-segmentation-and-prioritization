"""Step 5: evaluate on the held-out TEST session and measure speed.

Reports box + mask precision / recall / mAP50 / mAP50-95 and ms-per-image / FPS.
Saves runs/eval/<name>/metrics.json (use these numbers in your presentation).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from utils import ROOT, device_arg

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default=str(ROOT / "weights" / "pothole_seg_best.pt"))
    ap.add_argument("--data", default=str(ROOT / "data" / "processed" / "dataset.yaml"))
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="eval")
    ap.add_argument("--bench-images", type=int, default=100)
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    dev = device_arg(args.device)
    model = YOLO(args.weights)
    m = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=dev,
        project=str(ROOT / "runs" / "eval"),
        name=args.name,
        exist_ok=True,
        plots=True,
    )
    res = {
        "split": args.split,
        "weights": str(args.weights),
        "data": str(args.data),
        "imgsz": args.imgsz,
        "box": {
            "precision": float(m.box.mp),
            "recall": float(m.box.mr),
            "f1": round(float(2 * m.box.mp * m.box.mr / max(m.box.mp + m.box.mr, 1e-9)), 4),
            "mAP50": float(m.box.map50),
            "mAP50-95": float(m.box.map),
        },
        "mask": {
            "precision": float(m.seg.mp),
            "recall": float(m.seg.mr),
            "f1": round(float(2 * m.seg.mp * m.seg.mr / max(m.seg.mp + m.seg.mr, 1e-9)), 4),
            "mAP50": float(m.seg.map50),
            "mAP50-95": float(m.seg.map),
        },
    }

    # speed benchmark (pure model time per frame, batch size 1)
    from ultralytics.data.utils import check_det_dataset

    img_dir = Path(check_det_dataset(args.data).get(args.split, Path(args.data).parent / "images" / args.split))
    imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)[: args.bench_images] if img_dir.is_dir() else []
    if imgs:
        for p in imgs[:5]:
            model.predict(str(p), imgsz=args.imgsz, device=dev, verbose=False)  # warm-up
        times = []
        for p in imgs:
            if torch.cuda.is_available() and dev != "cpu":
                torch.cuda.synchronize()
            t = time.perf_counter()
            model.predict(str(p), imgsz=args.imgsz, device=dev, verbose=False)
            if torch.cuda.is_available() and dev != "cpu":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 1000)
        med = statistics.median(times)
        res["speed"] = {"median_ms_per_image": round(med, 1), "fps": round(1000 / med, 1), "n": len(times)}

    out = ROOT / "runs" / "eval" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"\nSaved {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
