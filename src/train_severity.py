"""Step 3b (optional): train the RGB severity classifier (low / medium / high).

Needs data/severity/ from make_severity_dataset.py.  Best weights -> weights/severity_best.pt
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from utils import ROOT, device_arg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(ROOT / "data" / "severity"))
    ap.add_argument("--model", default="yolo26n-cls.pt")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="severity_cls")
    args = ap.parse_args()

    from ultralytics import YOLO

    if not (Path(args.data) / "train").exists():
        raise SystemExit("Run python src/make_severity_dataset.py first.")
    runs = ROOT / "runs"
    model = YOLO(args.model)
    # Keep shadow/texture depth cues intact: disable random erasing & heavy color jitter
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device_arg(args.device),
        project=str(runs),
        name=args.name,
        exist_ok=True,
        patience=args.patience,
        amp=True,
        cos_lr=True,
        dropout=args.dropout,
        auto_augment=None,
        erasing=0.0,
        fliplr=0.5,
        hsv_h=0.005,
        hsv_s=0.15,
        hsv_v=0.15,
        seed=0,
    )
    best = runs / args.name / "weights" / "best.pt"
    if best.exists():
        dst = ROOT / "weights" / "severity_best.pt"
        dst.parent.mkdir(exist_ok=True)
        shutil.copy2(best, dst)
        print(f"\nBest classifier copied to {dst}")
        print("Evaluate on the held-out crops: python src/evaluate_severity.py")


if __name__ == "__main__":
    main()
