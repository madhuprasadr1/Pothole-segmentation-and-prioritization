"""Transparent repair-priority score used by infer_video.py.

priority (0-100) = 100 * ( 0.45 * severity
                         + 0.20 * size
                         + 0.15 * detection confidence
                         + 0.20 * exposure )

severity  : low 0.33 / medium 0.66 / high 1.0   (from the severity classifier or heuristic)
size      : max mask area / frame area, saturating at 10 %
exposure  : how many road users are put at risk - set with --road-class
Bands     : P1 >= 70 (repair first), P2 >= 45, else P3.
The weights are a starting point - tune them with a civil engineer / the road authority.
"""
from __future__ import annotations

ROAD_EXPOSURE = {"highway": 1.0, "arterial": 0.8, "collector": 0.65, "local": 0.5, "lane": 0.3}
SEV_SCORE = {0: 0.33, 1: 0.66, 2: 1.0}
WEIGHTS = {"severity": 0.45, "size": 0.20, "conf": 0.15, "exposure": 0.20}


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def priority_score(sev_level: int, max_area_ratio: float, mean_conf: float, exposure: float) -> float:
    if sev_level not in SEV_SCORE:
        raise ValueError(f"Unknown severity level {sev_level!r}; expected one of {sorted(SEV_SCORE)}.")
    if max_area_ratio < 0:
        raise ValueError(f"max_area_ratio must be non-negative, got {max_area_ratio}.")
    size = min(1.0, float(max_area_ratio) / 0.10)
    conf = _clamp01(mean_conf)
    exp = _clamp01(exposure)
    s = (
        WEIGHTS["severity"] * SEV_SCORE[sev_level]
        + WEIGHTS["size"] * size
        + WEIGHTS["conf"] * conf
        + WEIGHTS["exposure"] * exp
    )
    return round(100.0 * s, 1)


def band(score: float) -> str:
    return "P1" if score >= 70 else "P2" if score >= 45 else "P3"
