"""Step 4: train YOLO26 instance segmentation on PothRGBD or combined multi-weather datasets.

Defaults are tuned for a 4-8 GB VRAM laptop GPU (e.g. RTX 2050 / RTX 3050) on Windows:
  * yolo26n-seg / yolo26s-seg, 640 px, batch 8, 2 data-loader workers, mixed precision (AMP)
If you get "CUDA out of memory": use --batch 4 (or 2).
Results go to runs/<name>/ ; the best weights are also copied to weights/pothole_seg_best.pt
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from utils import ROOT, device_arg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None, help="Path to dataset.yaml (auto-picks data/combined if --combined)")
    ap.add_argument("--combined", action="store_true", help="Train on data/combined/dataset.yaml (MWPD + PothRGBD)")
    ap.add_argument("--model", default="yolo26n-seg.pt", help="yolo26n-seg.pt | yolo26s-seg.pt | yolo26m-seg.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--scale", type=float, default=0.75, help="random scale jitter (0.75 helps learn distant small potholes)")
    ap.add_argument("--mosaic", type=float, default=1.0, help="mosaic probability (use ~0.2-0.3 on pre-augmented Roboflow splits)")
    ap.add_argument("--mixup", type=float, default=0.1, help="mixup probability for weather/lighting robustness")
    ap.add_argument("--copy-paste", type=float, default=0.15, help="instance copy-paste augmentation")
    ap.add_argument("--lr0", type=float, default=None, help="initial learning rate (use e.g. 0.002 when fine-tuning an existing checkpoint)")
    ap.add_argument("--lrf", type=float, default=0.01, help="final OneCycle/Cosine LR factor (lr0 * lrf)")
    ap.add_argument("--close-mosaic", type=int, default=10, help="disable mosaic for the final N epochs")
    ap.add_argument("--warmup-epochs", type=float, default=3.0)
    ap.add_argument("--freeze", type=int, default=0, help="freeze first N layers when fine-tuning on a small dataset")
    ap.add_argument("--device", default="0", help="0 for the first GPU, or cpu")
    ap.add_argument("--name", default="pothole_seg")
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--cache", default="False", choices=["False", "ram", "disk"])
    ap.add_argument("--resume", action="store_true", help="resume the last interrupted run of --name")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    if args.data is None:
        args.data = str(ROOT / "data" / ("combined" if args.combined else "processed") / "dataset.yaml")

    if str(args.device) != "cpu" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Run python src/check_gpu.py and re-install the CUDA build of PyTorch.")
    if not Path(args.data).exists():
        hint = "python src/merge_datasets.py" if args.combined else "python src/prepare_dataset.py"
        raise SystemExit(f"{args.data} not found. Run {hint} first.")

    runs = ROOT / "runs"
    if args.resume:
        last = runs / args.name / "weights" / "last.pt"
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(args.model)  # downloads pretrained COCO weights on first use
        extra_kw = {"lr0": args.lr0} if args.lr0 is not None else {}
        if args.freeze > 0:
            extra_kw["freeze"] = args.freeze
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
            lrf=args.lrf,
            close_mosaic=args.close_mosaic,
            warmup_epochs=args.warmup_epochs,
            cache=False if args.cache == "False" else args.cache,
            # augmentation: road scenes - flip left/right, never upside-down; multi-scale & weather jitter
            fliplr=0.5,
            flipud=0.0,
            degrees=5.0,
            translate=0.1,
            scale=args.scale,
            hsv_h=0.015,
            hsv_s=0.6,
            hsv_v=0.45,
            mosaic=args.mosaic,
            mixup=args.mixup,
            copy_paste=args.copy_paste,
            seed=0,
            plots=True,
            **extra_kw,
        )

    best = runs / args.name / "weights" / "best.pt"
    if best.exists():
        dst = ROOT / "weights" / "pothole_seg_best.pt"
        dst.parent.mkdir(exist_ok=True)
        shutil.copy2(best, dst)
        print(f"\nBest weights copied to {dst}")
        print(f"Next: python src/evaluate.py --data {args.data}")


if __name__ == "__main__":
    main()
