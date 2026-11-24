"""Leaf segmentation for single detached leaves photographed on a light, low-chroma background.

Design based on the Phase 2 audit of the coffee set (one top-down leaf per image on
white/grey paper, soft shadows, leaves ranging from dark green to yellow/brown/necrotic):

1. Convert to CIE LAB and compute **chroma** C* = sqrt(a*² + b*²). Paper and shadows are
   near-neutral (low chroma) whatever their brightness; leaf tissue — green, yellow or
   brown — is chromatic. Hue is deliberately NOT used, so yellow/brown leaves are kept.
2. Gaussian blur, then Otsu threshold on chroma (clamped to ``min_threshold`` so a nearly
   all-leaf frame can't push the threshold into background noise).
   PLUS a darkness cue: pixels with L < ``dark_L_threshold`` are also foreground. Dark
   brown/purple necrotic tissue is nearly achromatic (chroma ~10-20) and is lost by the
   chroma cue when it reaches the leaf margin; paper, even in shadow, stays far brighter
   (audit: darkest 0.5% of background L >= ~120 on clean images; necrosis L ~20-90).
3. Morphological opening (remove specks) then closing (bridge veins/glare).
4. Keep the largest connected component (one leaf per image).
5. Fill interior holes (dark necrotic spots, white lesions, specular glare) — any background
   region not connected to the image border. Notches/tears open to the border stay excluded.

Everything is deterministic: no randomness, fixed kernels, integer thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass(frozen=True)
class SegmentationParams:
    blur_ksize: int = 5
    min_threshold: float = 12.0  # chroma units; floor for the Otsu threshold
    dark_L_threshold: float | None = 90.0  # OpenCV 8-bit L (0-255); None disables darkness cue
    open_ksize: int = 5
    close_ksize: int = 15
    tiny_coverage: float = 0.10  # flag if leaf < 10% of frame
    full_frame_coverage: float = 0.90  # flag if leaf > 90% of frame
    min_largest_component_share: float = 0.90  # flag fragmented masks


@dataclass
class SegmentationResult:
    mask: np.ndarray  # bool, HxW, True = leaf
    bbox: tuple[int, int, int, int]  # x, y, w, h (of the mask); (0,0,0,0) if empty
    coverage: float  # fraction of image area
    chroma_threshold: float
    otsu_threshold: float
    largest_component_share: float  # largest CC area / all foreground area before selection
    hole_fill_fraction: float  # area added by hole filling / final area
    border_sides_touched: int  # 0..4
    flags: list[str] = field(default_factory=list)


def lab_chroma(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    return np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)


def lab_lightness(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)


def _ellipse(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    inv = (~mask).astype(np.uint8)
    n, labels = cv2.connectedComponents(inv, connectivity=4)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    holes = ~np.isin(labels, border) & (inv > 0)
    return mask | holes


def segment_leaf(rgb: np.ndarray, params: SegmentationParams = SegmentationParams()) -> SegmentationResult:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("segment_leaf expects an HxWx3 uint8 RGB image")
    h, w = rgb.shape[:2]

    chroma = lab_chroma(rgb)
    chroma = cv2.GaussianBlur(chroma, (params.blur_ksize, params.blur_ksize), 0)
    c8 = np.clip(np.rint(chroma), 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(c8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(float(otsu), params.min_threshold)
    fg = c8 > thr
    if params.dark_L_threshold is not None:
        light = cv2.GaussianBlur(lab_lightness(rgb), (params.blur_ksize, params.blur_ksize), 0)
        fg |= light < params.dark_L_threshold

    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, _ellipse(params.open_ksize))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, _ellipse(params.close_ksize))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    flags: list[str] = []
    if n <= 1:
        empty = np.zeros((h, w), bool)
        return SegmentationResult(empty, (0, 0, 0, 0), 0.0, thr, float(otsu), 0.0, 0.0, 0, ["empty_mask"])

    areas = stats[1:, cv2.CC_STAT_AREA]
    k = int(np.argmax(areas)) + 1
    share = float(areas.max() / areas.sum())
    leaf = labels == k
    before = int(leaf.sum())
    leaf = _fill_holes(leaf)
    after = int(leaf.sum())

    ys, xs = np.nonzero(leaf)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    bbox = (int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1))
    coverage = after / (h * w)
    sides = int(leaf[0].any()) + int(leaf[-1].any()) + int(leaf[:, 0].any()) + int(leaf[:, -1].any())

    if coverage < params.tiny_coverage:
        flags.append("tiny_mask")
    if coverage > params.full_frame_coverage:
        flags.append("near_full_frame")
    if share < params.min_largest_component_share:
        flags.append("fragmented")
    if float(otsu) < params.min_threshold:
        flags.append("otsu_below_floor")
    if sides >= 3:
        flags.append("touches_3plus_borders")

    return SegmentationResult(leaf, bbox, coverage, thr, float(otsu), share, (after - before) / after, sides, flags)


def crop_to_mask(rgb: np.ndarray, mask: np.ndarray, pad: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Crop image and mask to the mask's bounding box (+pad, clipped to the frame)."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise ValueError("Cannot crop to an empty mask")
    h, w = mask.shape
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, h)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, w)
    return rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]


def overlay(rgb: np.ndarray, mask: np.ndarray, color=(255, 0, 255), alpha: float = 0.45) -> np.ndarray:
    """Visualisation: tint background, draw mask contour."""
    out = rgb.copy()
    bg = ~mask
    out[bg] = (out[bg] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, (255, 0, 0), 2)
    return out
