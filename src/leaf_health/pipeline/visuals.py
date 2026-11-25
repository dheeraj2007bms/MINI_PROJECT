"""In-memory annotated visuals for the leaf report (no files written, no Phase 2 code modified)."""

from __future__ import annotations

import cv2
import numpy as np

from leaf_health.preprocessing.segmentation import overlay, segment_leaf

BOX_RGB = (255, 196, 0)


def _thickness(img: np.ndarray) -> int:
    return max(2, int(round(max(img.shape[:2]) / 300)))


def detection_overlay(rgb: np.ndarray, box, score: float | None = None, label: str = "leaf") -> np.ndarray:
    """Copy of ``rgb`` with the detector box (and score) drawn on it; unchanged copy if box is None."""
    out = np.ascontiguousarray(rgb.copy())
    if box is None:
        return out
    t = _thickness(out)
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(out, (x1, y1), (x2, y2), BOX_RGB, t)
    text = f"{label} {score:.2f}" if score is not None else label
    scale = max(0.5, max(out.shape[:2]) / 1600)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
    ty = y1 - 6 if y1 - th - base - 6 > 0 else y1 + th + base + 6
    cv2.rectangle(out, (x1, ty - th - base), (x1 + tw + 8, ty + base), BOX_RGB, -1)
    cv2.putText(out, text, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), max(1, t - 1), cv2.LINE_AA)
    return out


def segmentation_overlay(rgb: np.ndarray) -> tuple[np.ndarray, dict]:
    """Phase 2 segmentation mask overlay (background tinted, mask contour drawn) + mask stats."""
    seg = segment_leaf(rgb)
    return overlay(rgb, seg.mask), {"mask_coverage": round(float(seg.coverage), 4), "flags": list(seg.flags)}


def to_png_bytes(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()
