"""Leaf segmentation: valid binary masks, determinism, robustness to necrosis/shadow."""

import cv2
import numpy as np
import pandas as pd
import pytest
from conftest import make_synthetic_leaf

from leaf_health.preprocessing.io import load_working_rgb, resize_max_side
from leaf_health.preprocessing.segmentation import SegmentationParams, crop_to_mask, segment_leaf


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


def test_mask_is_valid_binary(synthetic_leaf):
    img, _ = synthetic_leaf
    r = segment_leaf(img)
    assert r.mask.dtype == bool and r.mask.shape == img.shape[:2]
    assert set(np.unique(r.mask)) <= {False, True}
    assert 0 < r.coverage < 1
    x, y, w, h = r.bbox
    ys, xs = np.nonzero(r.mask)
    assert (x, y, w, h) == (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)


def test_deterministic(synthetic_leaf):
    img, _ = synthetic_leaf
    a, b = segment_leaf(img), segment_leaf(img.copy())
    assert np.array_equal(a.mask, b.mask) and a.coverage == b.coverage and a.bbox == b.bbox


def test_matches_ground_truth_and_excludes_shadow(synthetic_leaf):
    img, gt = synthetic_leaf
    m = segment_leaf(img).mask
    assert iou(m, gt) > 0.97
    shadow_only = np.zeros_like(gt)
    cv2.ellipse(shadow_only.view(np.uint8), (256 + 6, 192 + 14), (184, 115), 0, 0, 360, 1, -1)
    shadow_only &= ~gt
    assert shadow_only.sum() > 500  # the test region is real, not vacuous
    assert m[shadow_only].mean() < 0.05  # grey shadow stays background


def test_necrotic_edge_included_by_darkness_cue():
    img, gt = make_synthetic_leaf(shadow=False)
    with_dark = segment_leaf(img).mask
    chroma_only = segment_leaf(img, SegmentationParams(dark_L_threshold=None)).mask
    assert iou(with_dark, gt) > iou(chroma_only, gt)
    assert iou(with_dark, gt) > 0.97


@pytest.mark.parametrize("leaf_rgb", [(40, 110, 35), (200, 190, 40), (150, 100, 40)])
def test_green_yellow_brown_leaves(leaf_rgb):
    img, gt = make_synthetic_leaf(leaf_rgb=leaf_rgb)
    assert iou(segment_leaf(img).mask, gt) > 0.95


def test_blank_paper_gives_empty_mask():
    paper = np.full((200, 300, 3), (205, 205, 200), np.uint8)
    r = segment_leaf(paper)
    assert not r.mask.any() and "empty_mask" in r.flags and r.coverage == 0


def test_rejects_non_rgb_uint8():
    with pytest.raises(ValueError):
        segment_leaf(np.zeros((10, 10), np.uint8))


def test_crop_to_mask(synthetic_leaf):
    img, _ = synthetic_leaf
    m = segment_leaf(img).mask
    c, cm = crop_to_mask(img, m, pad=5)
    assert c.shape[:2] == cm.shape and cm.sum() == m.sum()


def test_resize_max_side_never_upscales():
    a = np.zeros((100, 200, 3), np.uint8)
    assert resize_max_side(a, 1024).shape == a.shape
    assert resize_max_side(np.zeros((3000, 4000, 3), np.uint8), 1024).shape == (768, 1024, 3)


# ---------- integration on real data ----------

@pytest.mark.dataset
def test_real_images_deterministic_and_match_cached_masks():
    from leaf_health.config import PROJECT_ROOT
    from leaf_health.data.coffee import load_coffee_records
    rec = load_coffee_records().set_index("id")
    for i in ["cof_1", "cof_134", "cof_366", "cof_402"]:
        rgb = load_working_rgb(rec.loc[i, "image_path"])
        a, b = segment_leaf(rgb), segment_leaf(rgb)
        assert np.array_equal(a.mask, b.mask)
        cached = PROJECT_ROOT / "data/interim/masks" / f"{i}.png"
        if cached.exists():
            assert np.array_equal(cv2.imread(str(cached), cv2.IMREAD_GRAYSCALE) > 0, a.mask)


@pytest.mark.dataset
def test_segmentation_qc_all_425_in_sane_range():
    from leaf_health.config import PROJECT_ROOT
    qc = pd.read_csv(PROJECT_ROOT / "reports/phase2_audit/segmentation_qc.csv")
    assert len(qc) == 425
    assert qc.coverage.between(0.10, 0.90).all()
    assert (qc.largest_component_share > 0.95).all()
    assert (qc.solidity > 0.80).all()
