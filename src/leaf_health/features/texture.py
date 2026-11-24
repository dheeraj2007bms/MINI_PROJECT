"""GLCM texture features computed strictly on leaf-pixel pairs.

Method (documented, fixed):
- Grayscale: OpenCV RGB->GRAY (0.299R + 0.587G + 0.114B), uint8.
- Quantisation: fixed (not per-image) to ``LEVELS`` = 32 grey levels: q = gray * 32 // 256,
  stored as 1..32. Background pixels are set to level 0.
- GLCM: ``skimage.feature.graycomatrix`` with ``levels = 33``, symmetric, unnormalised, for
  distances ``DISTANCES`` = (1, 2, 4) px (at the 1024x768 working resolution) and angles
  ``ANGLES`` = 0°, 45°, 90°, 135°.
- Background exclusion: row 0 and column 0 (every pair involving a background pixel) are
  dropped, then each matrix is renormalised. So only leaf–leaf pixel pairs contribute, and
  the features are exactly invariant to background content.
- Properties: contrast, dissimilarity, homogeneity, energy, correlation, ASM.
- Per distance, the 4 angles are summarised as mean and range (max − min) — the standard
  Haralick rotation-tolerant summary.
Feature names: ``glcm_<prop>_d<dist>_<mean|range>`` (6 props × 3 distances × 2 = 36 features).
"""

from __future__ import annotations

import numpy as np
from skimage.feature import graycomatrix, graycoprops

import cv2

LEVELS = 32
DISTANCES = (1, 2, 4)
ANGLES = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")


def quantize_masked(gray: np.ndarray, mask: np.ndarray, levels: int = LEVELS) -> np.ndarray:
    q = (gray.astype(np.uint16) * levels // 256).astype(np.uint8) + 1  # 1..levels
    q[~mask] = 0
    return q


def leaf_glcm(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Normalised GLCM over leaf–leaf pairs only: shape (LEVELS, LEVELS, len(DISTANCES), len(ANGLES))."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    q = quantize_masked(gray, mask)
    P = graycomatrix(q, distances=DISTANCES, angles=ANGLES, levels=LEVELS + 1, symmetric=True, normed=False)
    P = P[1:, 1:, :, :].astype(np.float64)  # drop background row/col
    totals = P.sum(axis=(0, 1), keepdims=True)
    if (totals == 0).any():
        raise ValueError("No leaf–leaf pixel pairs for some distance/angle (mask too small/thin)")
    return P / totals


def glcm_features(rgb: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    if not mask.any():
        raise ValueError("empty mask: no leaf pixels")
    P = leaf_glcm(rgb, mask)
    feats: dict[str, float] = {}
    for prop in PROPS:
        vals = graycoprops(P, prop)  # (n_dist, n_angle)
        for di, d in enumerate(DISTANCES):
            v = vals[di]
            feats[f"glcm_{prop}_d{d}_mean"] = float(v.mean())
            feats[f"glcm_{prop}_d{d}_range"] = float(v.max() - v.min())
    return feats
