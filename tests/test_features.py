"""Colour + GLCM features: correctness, determinism, finiteness, background invariance."""

import numpy as np
import pandas as pd
import pytest
from conftest import make_synthetic_leaf

from leaf_health.features.color import color_features
from leaf_health.features.pipeline import extract_features_from_arrays, feature_mask
from leaf_health.features.texture import DISTANCES, PROPS, glcm_features
from leaf_health.preprocessing.segmentation import segment_leaf

N_FEATURES = 103


@pytest.fixture
def leaf():
    img, _ = make_synthetic_leaf()
    return img, segment_leaf(img).mask


def test_feature_count_and_names(leaf):
    f = extract_features_from_arrays(*leaf)
    assert len(f) == N_FEATURES
    assert sum(k.startswith("glcm_") for k in f) == len(PROPS) * len(DISTANCES) * 2
    assert all(k.split("_")[0] in {"rgb", "hsv", "lab", "glcm"} for k in f)
    # no greenness / vegetation-index proxies
    assert not any(s in k.lower() for k in f for s in ("exg", "gli", "vari", "green_index", "greenness", "spad"))


def test_deterministic(leaf):
    assert extract_features_from_arrays(*leaf) == extract_features_from_arrays(leaf[0].copy(), leaf[1].copy())


def test_all_finite(leaf):
    assert np.isfinite(list(extract_features_from_arrays(*leaf).values())).all()


def test_background_pixel_invariance(leaf):
    """Arbitrary changes to background pixels must not change any feature."""
    img, mask = leaf
    rng = np.random.default_rng(0)
    noisy = img.copy()
    noisy[~mask] = rng.integers(0, 256, (int((~mask).sum()), 3), dtype=np.uint8)
    black = img.copy()
    black[~mask] = 0
    ref = extract_features_from_arrays(img, mask)
    assert extract_features_from_arrays(noisy, mask) == ref
    assert extract_features_from_arrays(black, mask) == ref


def test_uniform_leaf_known_values():
    img = np.full((100, 120, 3), 255, np.uint8)
    mask = np.zeros((100, 120), bool)
    mask[20:80, 20:100] = True
    img[mask] = (50, 120, 40)
    c = color_features(img, mask)
    assert c["rgb_R_mean"] == 50 and c["rgb_G_mean"] == 120 and c["rgb_B_mean"] == 40
    assert c["rgb_G_std"] == 0 and c["rgb_G_iqr"] == 0
    g = glcm_features(img, mask)
    for d in DISTANCES:
        assert g[f"glcm_contrast_d{d}_mean"] == 0
        assert g[f"glcm_homogeneity_d{d}_mean"] == pytest.approx(1)
        assert g[f"glcm_energy_d{d}_mean"] == pytest.approx(1)


def test_known_colour_statistics():
    img = np.zeros((1, 4, 3), np.uint8)
    img[0, :, 0] = [10, 20, 30, 40]
    mask = np.ones((1, 4), bool)
    c = color_features(img, mask)
    assert c["rgb_R_mean"] == 25 and c["rgb_R_median"] == 25
    assert c["rgb_R_std"] == pytest.approx(np.std([10, 20, 30, 40]))
    assert c["rgb_R_iqr"] == pytest.approx(np.percentile([10, 20, 30, 40], 75) - np.percentile([10, 20, 30, 40], 25))


def test_hue_is_circular():
    """Hues 178 and 2 (OpenCV units) straddle red; circular mean must be ~0, not ~90."""
    import cv2
    hsv = np.zeros((1, 2, 3), np.uint8)
    hsv[0, :, 0] = [178, 2]
    hsv[0, :, 1:] = 200
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    c = color_features(rgb, np.ones((1, 2), bool))
    assert min(c["hsv_H_circmean"], 180 - c["hsv_H_circmean"]) < 2


def test_texture_responds_to_texture():
    rng = np.random.default_rng(1)
    mask = np.ones((80, 80), bool)
    smooth = np.full((80, 80, 3), 120, np.uint8)
    rough = np.clip(120 + rng.normal(0, 30, (80, 80, 1)), 0, 255).astype(np.uint8).repeat(3, axis=2)
    assert glcm_features(rough, mask)["glcm_contrast_d1_mean"] > glcm_features(smooth, mask)["glcm_contrast_d1_mean"]


def test_empty_mask_raises():
    img = np.zeros((10, 10, 3), np.uint8)
    with pytest.raises(ValueError):
        color_features(img, np.zeros((10, 10), bool))
    with pytest.raises(ValueError):
        glcm_features(img, np.zeros((10, 10), bool))


def test_feature_mask_is_eroded_subset(leaf):
    _, mask = leaf
    fm = feature_mask(mask)
    assert fm.sum() < mask.sum() and not (fm & ~mask).any()


# ---------- integration on the real feature table ----------

@pytest.fixture(scope="module")
def table():
    from leaf_health.config import PROJECT_ROOT
    return pd.read_csv(PROJECT_ROOT / "data/processed/coffee_features.csv")


def test_feature_table_shape_and_links(table):
    from leaf_health.data.splits import load_split_manifest
    assert len(table) == 425 and table.id.is_unique
    m = load_split_manifest().set_index("id")
    assert (table.set_index("id").split == m.loc[table.id, "split"]).all()
    assert table.shape[1] == 2 + N_FEATURES


def test_feature_table_has_no_labels(table):
    forbidden = {"spad", "health", "label", "SPAD"}
    assert not any(f in c for c in table.columns for f in forbidden)


def test_feature_table_finite(table):
    X = table.drop(columns=["id", "split"]).to_numpy(np.float64)
    assert np.isfinite(X).all()
    assert (table.drop(columns=["id", "split"]).nunique() > 1).all()  # no constant columns


@pytest.mark.dataset
def test_feature_table_reproducible_for_sample(table):
    from leaf_health.data.coffee import load_coffee_records
    from leaf_health.features.pipeline import extract_features
    rec = load_coffee_records().set_index("id")
    t = table.set_index("id")
    for i in ["cof_1", "cof_134", "cof_402"]:
        f = extract_features(rec.loc[i, "image_path"])
        for k, v in f.items():
            assert v == pytest.approx(t.loc[i, k], rel=1e-6, abs=1e-9), (i, k)
