"""Shared synthetic fixtures: a leaf-on-paper image with known ground-truth mask."""

import cv2
import numpy as np
import pytest


def make_synthetic_leaf(h=384, w=512, leaf_rgb=(40, 110, 35), seed=0, necrotic_edge=True, shadow=True):
    """Paper background (light grey, slight noise), elliptical leaf, optional dark-brown
    necrotic patch touching the leaf margin, a dark interior spot and a soft grey shadow."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (205, 205, 200), np.uint8)
    img = np.clip(img.astype(np.int16) + rng.integers(-4, 5, img.shape), 0, 255).astype(np.uint8)
    gt = np.zeros((h, w), np.uint8)
    center, axes = (w // 2, h // 2), (int(w * 0.36), int(h * 0.30))
    if shadow:  # neutral grey shadow offset below the leaf (must NOT be segmented)
        cv2.ellipse(img, (center[0] + 6, center[1] + 14), axes, 0, 0, 360, (160, 160, 157), -1)
    cv2.ellipse(gt, center, axes, 0, 0, 360, 1, -1)
    img[gt > 0] = leaf_rgb
    tex = rng.integers(-6, 7, (h, w, 1))
    img[gt > 0] = np.clip(img[gt > 0].astype(np.int16) + tex[gt > 0], 0, 255).astype(np.uint8)
    if necrotic_edge:  # dark, low-chroma brown region reaching the margin
        patch = np.zeros_like(gt)
        cv2.circle(patch, (center[0] + axes[0] - 10, center[1]), 40, 1, -1)
        img[(patch > 0) & (gt > 0)] = (60, 45, 38)
    cv2.circle(img, (center[0] - 40, center[1] - 10), 8, (20, 20, 20), -1)  # interior dark spot
    return img, gt.astype(bool)


@pytest.fixture
def synthetic_leaf():
    return make_synthetic_leaf()
