"""Shared helpers for the pothole project."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TS_RE = re.compile(r"(\d{8})_(\d{6})")

SEV_NAMES = ["low", "medium", "high"]
SEV_LEVEL = {"low": 0, "medium": 1, "high": 2}
# BGR colours for OpenCV drawing
SEV_COLORS = {0: (80, 200, 80), 1: (0, 165, 255), 2: (0, 0, 230)}


def parse_ts(name: str) -> datetime:
    """Extract the capture time from names like 20250305_142107_color_png.rf.xxx.jpg."""
    m = TS_RE.search(name)
    if not m:
        raise ValueError(f"No YYYYMMDD_HHMMSS timestamp in file name: {name}")
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")


def ts_key(name: str) -> str:
    m = TS_RE.search(name)
    if not m:
        raise ValueError(f"No timestamp in file name: {name}")
    return f"{m.group(1)}_{m.group(2)}"


def read_polygons(label_path: Path, w: int, h: int):
    """YOLO-seg label file -> list of (class_id, Nx2 float array in pixels).

    Lines that are not polygons (plain boxes) are skipped.
    """
    out = []
    label_path = Path(label_path)
    if not label_path.exists():
        return out
    for line in label_path.read_text().splitlines():
        p = line.split()
        if len(p) < 7:  # class + at least 3 points
            continue
        vals = p[1:]
        if len(vals) % 2:
            vals = vals[:-1]
        pts = np.array(vals, dtype=float).reshape(-1, 2) * [w, h]
        out.append((int(float(p[0])), pts))
    return out


def find_raw_root(raw: Path) -> Path:
    """Locate the PothRGBD folder containing images/, labels/, and depths/ below `raw`."""
    raw = Path(raw)
    cands = [raw] + sorted(p for p in raw.rglob("*") if p.is_dir())
    for require_depths in (True, False):
        for c in cands:
            if (c / "images").is_dir() and (c / "labels").is_dir():
                if not require_depths or (c / "depths").is_dir():
                    return c
    raise FileNotFoundError(
        f"Could not find a folder with 'images' and 'labels' inside {raw}.\n"
        "Copy the contents of 'PUBLIC POTHOLE DATASET' (images/, labels/, depths/) into data/raw/."
    )


def device_arg(device: str):
    """'0' -> 0 (GPU index), 'cpu' stays 'cpu'."""
    return int(device) if str(device).isdigit() else device
