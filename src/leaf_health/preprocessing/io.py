"""Image I/O shared by audit, segmentation and feature extraction.

Conventions (fixed for the whole project):
- Images are returned as **RGB** uint8 arrays (OpenCV decodes BGR; we convert once here).
- EXIF orientation IS applied (OpenCV default). In the coffee set, 168/425 images carry a
  90° rotation tag (6 or 8); after orientation all 425 are 4000x3000 landscape.
- Paths are read via ``np.fromfile`` + ``cv2.imdecode`` so names with spaces are safe.
- Downscaling uses INTER_AREA (deterministic, anti-aliased).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

WORKING_MAX_SIDE = 1024  # working resolution for segmentation + features (4000x3000 -> 1024x768)


class ImageDecodeError(IOError):
    pass


def load_rgb(path: str | Path) -> np.ndarray:
    """Fully decode an image to an RGB uint8 array with EXIF orientation applied."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        raise ImageDecodeError(f"Empty file: {path}")
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ImageDecodeError(f"OpenCV could not decode: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize_max_side(img: np.ndarray, max_side: int = WORKING_MAX_SIDE) -> np.ndarray:
    """Downscale so the longer side equals ``max_side`` (never upscales)."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return img.copy()
    size = (round(w * scale), round(h * scale))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def load_working_rgb(path: str | Path, max_side: int = WORKING_MAX_SIDE) -> np.ndarray:
    return resize_max_side(load_rgb(path), max_side)
