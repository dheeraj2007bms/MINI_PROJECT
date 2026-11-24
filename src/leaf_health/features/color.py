"""Per-channel colour statistics computed strictly on leaf pixels.

Colour spaces (all from the same RGB uint8 input, OpenCV 8-bit conventions):
- ``rgb_R/G/B``        : 0–255
- ``hsv_S/V``          : 0–255 (linear statistics)
- ``hsv_H``            : OpenCV hue 0–179 (= degrees/2). Hue is circular, so only the
                          circular mean / circular std are reported (in OpenCV hue units).
- ``lab_L/a/b``        : OpenCV 8-bit LAB (L scaled 0–255; a, b offset by +128)

Statistics per linear channel: mean, std, median, p10, p25, p75, p90, iqr.
No vegetation indices / greenness proxies are derived.
"""

from __future__ import annotations

import cv2
import numpy as np

LINEAR_STATS = ("mean", "std", "median", "p10", "p25", "p75", "p90", "iqr")


def _linear_stats(v: np.ndarray, prefix: str) -> dict[str, float]:
    v = v.astype(np.float64)
    p10, p25, p50, p75, p90 = np.percentile(v, [10, 25, 50, 75, 90])
    return {f"{prefix}_mean": v.mean(), f"{prefix}_std": v.std(ddof=0), f"{prefix}_median": p50,
            f"{prefix}_p10": p10, f"{prefix}_p25": p25, f"{prefix}_p75": p75, f"{prefix}_p90": p90,
            f"{prefix}_iqr": p75 - p25}


def _circular_hue(h: np.ndarray, prefix: str) -> dict[str, float]:
    ang = h.astype(np.float64) * (2 * np.pi / 180.0)  # OpenCV hue 0..179 -> radians
    c, s = np.cos(ang).mean(), np.sin(ang).mean()
    r = float(np.hypot(c, s))
    mean = (np.arctan2(s, c) % (2 * np.pi)) * 180.0 / (2 * np.pi)
    std = np.sqrt(-2 * np.log(max(r, 1e-12))) * 180.0 / (2 * np.pi)
    return {f"{prefix}_circmean": float(mean), f"{prefix}_circstd": float(std), f"{prefix}_resultant_len": r}


def color_features(rgb: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    if not mask.any():
        raise ValueError("empty mask: no leaf pixels")
    feats: dict[str, float] = {}
    px = rgb[mask]  # N x 3, only leaf pixels
    for k, ch in enumerate("RGB"):
        feats.update(_linear_stats(px[:, k], f"rgb_{ch}"))

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[mask]
    feats.update(_circular_hue(hsv[:, 0], "hsv_H"))
    feats.update(_linear_stats(hsv[:, 1], "hsv_S"))
    feats.update(_linear_stats(hsv[:, 2], "hsv_V"))

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[mask]
    for k, ch in enumerate("Lab"):
        feats.update(_linear_stats(lab[:, k], f"lab_{ch}"))
    return {k: float(v) for k, v in feats.items()}
