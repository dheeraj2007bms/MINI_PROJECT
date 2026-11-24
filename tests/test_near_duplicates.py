"""Content-based same-leaf detection: positive control and degenerate-match guard."""

import cv2
import numpy as np
import pytest

from leaf_health.data.near_duplicates import leaf_sift, match_inliers
from leaf_health.data.hashing import dihedral_phashes, hamming, phash

pytestmark = pytest.mark.dataset


@pytest.fixture(scope="module")
def leaves():
    from leaf_health.config import PROJECT_ROOT
    from leaf_health.data.coffee import load_coffee_records
    from leaf_health.preprocessing.io import load_working_rgb
    from leaf_health.preprocessing.segmentation import segment_leaf
    rec = load_coffee_records().set_index("id")
    out = {}
    for i in ["cof_1", "cof_2", "cof_131", "cof_268"]:
        rgb = load_working_rgb(rec.loc[i, "image_path"])
        out[i] = (rgb, segment_leaf(rgb).mask)
    return out


def _rephoto(rgb):
    h, w = rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 137, 0.85)
    out = cv2.warpAffine(rgb, M, (w, h), borderValue=(205, 205, 200))
    return np.clip(out.astype(np.float32) * 1.1 - 8, 0, 255).astype(np.uint8)


def test_same_leaf_rephotographed_is_detected(leaves):
    from leaf_health.preprocessing.segmentation import segment_leaf
    rgb, mask = leaves["cof_1"]
    syn = _rephoto(rgb)
    _, inl = match_inliers(*leaf_sift(rgb, mask), *leaf_sift(syn, segment_leaf(syn).mask))
    assert inl >= 25


def test_different_leaves_not_flagged(leaves):
    _, inl = match_inliers(*leaf_sift(*leaves["cof_1"]), *leaf_sift(*leaves["cof_2"]))
    assert inl < 25


def test_degenerate_collapse_pair_rejected(leaves):
    """cof_131/cof_268 scored 273 'inliers' before the one-to-one + scale guard was added."""
    _, inl = match_inliers(*leaf_sift(*leaves["cof_131"]), *leaf_sift(*leaves["cof_268"]))
    assert inl < 25


def test_phash_dihedral_invariance(leaves):
    rgb, _ = leaves["cof_1"]
    h = phash(rgb)
    assert min(hamming(h, v) for v in dihedral_phashes(np.ascontiguousarray(np.rot90(rgb)))) <= 2
