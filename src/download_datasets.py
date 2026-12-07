"""Download or stage extra pothole datasets (MWPD and Severity-BBox) for stronger generalization.

Why needed? PothRGBD only has dry, close-range downward captures. Adding MWPD
(Multi-Weather Pothole Detection, 3,087 images across rain, puddles, shadows, and
dashcam views) + optional Pascal VOC severity boxes makes detection dramatically
stronger on real-world road and dashcam videos.

Supports TWO easy modes (no API key needed in browser-zip mode):
  1. Manual browser download (easiest):
       Download ZIPs from Kaggle and pass --mwpd-zip / --severity-zip:
       python src/download_datasets.py --mwpd-zip C:\\Users\\TARUN\\Downloads\\mwpd.zip
  2. Kaggle API (needs `pip install kaggle` and kaggle.json / KAGGLE_USERNAME + KAGGLE_KEY):
       python src/download_datasets.py --datasets mwpd
       python src/download_datasets.py --all
"""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

from utils import ROOT

DATASETS = {
    "mwpd": {
        "name": "Multi-Weather Pothole Detection (MWPD)",
        "kaggle_ref": "jocelyndumlao/multi-weather-pothole-detection-mwpd",
        "url": "https://www.kaggle.com/datasets/jocelyndumlao/multi-weather-pothole-detection-mwpd",
        "target_dir": ROOT / "data" / "raw_mwpd",
    },
    "severity_bbox": {
        "name": "Annotated Potholes with Severity Levels",
        "kaggle_ref": "idanbaru/annotated-potholes-with-severity-levels",
        "url": "https://www.kaggle.com/datasets/idanbaru/annotated-potholes-with-severity-levels",
        "target_dir": ROOT / "data" / "raw_severity_bbox",
    },
}


def extract_zip(zip_path: Path, target_dir: Path, clean: bool = False) -> Path:
    if not zip_path.is_file():
        raise FileNotFoundError(f"Zip archive not found: {zip_path}")
    if clean and target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path.name} -> {target_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    # Flatten nested archive.zip if Kaggle wrapped one inside
    nested = list(target_dir.glob("*.zip"))
    for nz in nested:
        print(f"Extracting nested archive {nz.name} ...")
        with zipfile.ZipFile(nz, "r") as zf:
            zf.extractall(target_dir)
        nz.unlink()
    return target_dir


def download_via_kaggle(key: str, force: bool = False) -> Path:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Kaggle API package not installed.\n"
            "Either run `pip install kaggle` (with ~/.kaggle/kaggle.json) OR download the ZIP in your browser:\n"
            f"  {DATASETS[key]['url']}\n"
            f"and run: python src/download_datasets.py --{key.split('_')[0]}-zip <path-to-zip>"
        ) from exc

    spec = DATASETS[key]
    target_dir: Path = spec["target_dir"]
    target_dir.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    print(f"Downloading {spec['kaggle_ref']} -> {target_dir} ...")
    api.dataset_download_files(spec["kaggle_ref"], path=str(target_dir), unzip=True, quiet=False, force=force)
    (target_dir / "provenance.json").write_text(json.dumps({"name": spec["name"], "kaggle_ref": spec["kaggle_ref"]}, indent=2))
    return target_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="Download all extra datasets via Kaggle API")
    ap.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), help="Download specific datasets via Kaggle API")
    ap.add_argument("--mwpd-zip", type=Path, help="Stage manually downloaded MWPD zip archive")
    ap.add_argument("--severity-zip", type=Path, help="Stage manually downloaded severity_bbox zip archive")
    ap.add_argument("--force", action="store_true", help="Force re-download via Kaggle API")
    args = ap.parse_args()

    if not any([args.all, args.datasets, args.mwpd_zip, args.severity_zip]):
        ap.print_help()
        raise SystemExit("\nSpecify --mwpd-zip / --severity-zip or --datasets mwpd / --all.")

    if args.mwpd_zip:
        extract_zip(args.mwpd_zip, DATASETS["mwpd"]["target_dir"])
    if args.severity_zip:
        extract_zip(args.severity_zip, DATASETS["severity_bbox"]["target_dir"])

    keys = sorted(DATASETS) if args.all else (args.datasets or [])
    for key in keys:
        download_via_kaggle(key, force=args.force)

    print("\nDataset staging complete.")
    print("Next: python src/merge_datasets.py")


if __name__ == "__main__":
    main()
