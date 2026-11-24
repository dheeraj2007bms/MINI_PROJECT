"""End-to-end feature extraction for one leaf image.

image path -> RGB (EXIF-oriented) -> 1024 px working resolution -> leaf mask (segment_leaf)
-> feature mask = mask eroded by ``EDGE_ERODE_PX`` (drops leaf/paper blended edge pixels and
contact shadow) -> colour stats + GLCM texture on feature-mask pixels only.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from leaf_health.features.color import color_features
from leaf_health.features.texture import glcm_features
from leaf_health.preprocessing.io import load_working_rgb
from leaf_health.preprocessing.segmentation import SegmentationParams, segment_leaf

EDGE_ERODE_PX = 3


def feature_mask(mask: np.ndarray, erode_px: int = EDGE_ERODE_PX) -> np.ndarray:
    if erode_px <= 0:
        return mask.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    return cv2.erode(mask.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def extract_features_from_arrays(rgb: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Features from an RGB image and a leaf mask (mask is eroded internally)."""
    fm = feature_mask(mask)
    feats = color_features(rgb, fm)
    feats.update(glcm_features(rgb, fm))
    return feats


def extract_features(path: str | Path, params: SegmentationParams = SegmentationParams()) -> dict[str, float]:
    rgb = load_working_rgb(path)
    seg = segment_leaf(rgb, params)
    return extract_features_from_arrays(rgb, seg.mask)
