"""Phase 3A: SPAD regression — leakage guards, metrics, artefacts, deterministic inference."""

import hashlib
import json
import re

import cv2
import joblib
import numpy as np
import pytest
import torch
from sklearn.metrics import mean_absolute_error, r2_score

from leaf_health.config import PROJECT_ROOT
from leaf_health.data.splits import load_split_manifest, manifest_sha256
from leaf_health.models.cnn import FILL_RGB, augment, build_model, leaf_crop, to_tensor
from leaf_health.models.data import HIGH_VARIANCE_STD, inverse_variance_weights, load_dev_frame, xy
from leaf_health.models.metrics import regression_metrics, stratified_metrics

MODELS = PROJECT_ROOT / "models"
CANDIDATE = MODELS / "spad_candidate.json"


# ---------------- metrics ----------------

def test_regression_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = rng.uniform(5, 70, 50)
    p = y + rng.normal(0, 3, 50)
    m = regression_metrics(y, p)
    assert m["mae"] == pytest.approx(mean_absolute_error(y, p))
    assert m["rmse"] == pytest.approx(np.sqrt(np.mean((y - p) ** 2)))
    assert m["r2"] == pytest.approx(r2_score(y, p))
    assert m["max_error"] == pytest.approx(np.max(np.abs(y - p)))


def test_stratified_metrics_split_on_threshold():
    y, p = np.arange(6.0), np.arange(6.0) + 1
    s = np.array([1, 2, HIGH_VARIANCE_STD, HIGH_VARIANCE_STD + 0.01, 10, 12])
    r = stratified_metrics(y, p, s)
    assert r["low_var"]["n"] == 3 and r["high_var"]["n"] == 3 and r["overall"]["n"] == 6


def test_metrics_reject_nonfinite():
    with pytest.raises(ValueError):
        regression_metrics([1.0, 2.0], [1.0, np.nan])


def test_inverse_variance_weights():
    w = inverse_variance_weights(np.array([0.5, 1.0, 5.0, 15.0]))
    assert w.mean() == pytest.approx(1.0) and np.all(np.diff(w) < 0)


# ---------------- leakage guards ----------------

@pytest.fixture(scope="module")
def dev():
    return load_dev_frame()


def test_dev_frame_has_no_test_rows(dev):
    m = load_split_manifest()
    test_ids = set(m.id[m.split == "test"])
    assert test_ids and not (set(dev.id) & test_ids)
    assert set(dev.split) == {"train", "val"}
    assert (dev.split == "train").sum() == 298 and (dev.split == "val").sum() == 64


def test_health_label_is_not_an_input(dev):
    assert "health_label_raw" not in dev.columns
    from leaf_health.models.data import feature_columns
    assert not any("health" in c or "label" in c or "spad" in c.lower() for c in feature_columns())


def test_dev_loader_never_unlocks_test(monkeypatch):
    import leaf_health.data.splits as splits

    def boom(*a, **k):
        raise AssertionError("get_split_ids must not be called during development")
    monkeypatch.setattr(splits, "get_split_ids", boom)
    assert len(load_dev_frame()) == 362


def test_no_test_unlock_in_phase3_code():
    files = list((PROJECT_ROOT / "src/leaf_health/models").glob("*.py")) + list((PROJECT_ROOT / "scripts").glob("phase3_*.py"))
    assert files
    pat = re.compile(r"allow_test\s*=\s*True")
    offenders = [f.name for f in files if pat.search(f.read_text())]
    assert not offenders, offenders


def test_split_manifest_still_locked():
    meta = json.loads((PROJECT_ROOT / "data/processed/coffee_splits.meta.json").read_text())
    assert manifest_sha256() == meta["manifest_sha256"]


@pytest.mark.dataset
def test_scaled_pipelines_were_fit_on_train_only(dev):
    tr = dev[dev.split == "train"]
    Xtr, _ = xy(tr)
    Xall, _ = xy(dev)
    checked = 0
    for art in sorted(MODELS.glob("tabular_*.joblib")):
        pipe = joblib.load(art)
        if "scaler" in pipe.named_steps:
            sc = pipe.named_steps["scaler"]
            assert sc.n_samples_seen_ == 298, art.name
            assert np.allclose(sc.mean_, Xtr.mean(axis=0)), art.name
            assert not np.allclose(sc.mean_, Xall.mean(axis=0)), art.name  # i.e. val not included
            checked += 1
        assert pipe.named_steps["model"].n_features_in_ == 103
    assert checked >= 3


@pytest.mark.dataset
def test_cnn_crop_cache_contains_no_test_images(dev):
    cache = PROJECT_ROOT / "data/interim/cnn_crops_224.npz"
    if not cache.exists():
        pytest.skip("CNN crop cache not built")
    ids = set(np.load(cache)["ids"])
    m = load_split_manifest()
    assert not ids & set(m.id[m.split == "test"])
    assert ids == set(dev.id)


# ---------------- CNN components ----------------

def test_leaf_crop_masks_background():
    rgb = np.full((120, 160, 3), 230, np.uint8)
    mask = np.zeros((120, 160), bool)
    mask[30:90, 40:120] = True
    rgb[mask] = (40, 120, 30)
    c = leaf_crop(rgb, mask, size=64)
    assert c.shape == (64, 64, 3)
    corners = np.array([c[0, 0], c[0, -1], c[-1, 0], c[-1, -1]])
    assert (corners == np.array(FILL_RGB)).all()
    assert not (c == 230).all(axis=2).any()  # no paper pixels survive


def test_augment_deterministic_and_geometry_only():
    x = to_tensor(np.random.default_rng(0).integers(0, 255, (4, 32, 32, 3), dtype=np.uint8))
    a = augment(x, torch.Generator().manual_seed(1))
    b = augment(x, torch.Generator().manual_seed(1))
    assert torch.equal(a, b) and a.shape == x.shape
    # a constant-colour image stays that colour in its interior (no colour jitter)
    const = to_tensor(np.full((2, 32, 32, 3), (40, 120, 30), np.uint8))
    out = augment(const, torch.Generator().manual_seed(3))
    assert torch.allclose(out[:, :, 14:18, 14:18], const[:, :, 14:18, 14:18], atol=1e-5)


def test_cnn_forward_shape():
    m = build_model(pretrained=False).eval()
    with torch.no_grad():
        assert m(torch.zeros(2, 3, 224, 224)).shape == (2, 1)


# ---------------- packaged candidate + inference ----------------

@pytest.fixture(scope="module")
def candidate():
    if not CANDIDATE.exists():
        pytest.fail("models/spad_candidate.json missing — run scripts/phase3_04_package.py")
    return json.loads(CANDIDATE.read_text())


def test_candidate_metadata(candidate, dev):
    tr = dev[dev.split == "train"]
    assert candidate["target"] == "spad_mean_computed"
    assert candidate["n_train"] == 298
    assert candidate["train_ids_sha256"] == hashlib.sha256(",".join(tr.id).encode()).hexdigest()
    assert candidate["split_manifest_sha256"] == manifest_sha256()
    assert (PROJECT_ROOT / candidate["artifact"]).exists()
    assert "test" not in json.dumps(candidate["validation_metrics"]).replace("test_", "")  # no test metrics recorded


@pytest.mark.dataset
def test_inference_deterministic_finite_plausible(candidate):
    from leaf_health.config import get_dataset
    from leaf_health.models.predict import predict_spad
    img_dir = get_dataset("coffee").path("images_dir")
    for i in ["cof_1", "cof_402"]:  # both are TRAIN leaves
        a = predict_spad(img_dir / f"{i}.jpg")
        b = predict_spad(img_dir / f"{i}.jpg")
        assert a == b
        assert a["ok"] and np.isfinite(a["spad"]) and 0 <= a["spad"] <= 100
        assert a["qc"]["segmentation_failure"] is False


def test_inference_flags_segmentation_failure(tmp_path, candidate):
    from leaf_health.models.predict import predict_spad
    p = tmp_path / "blank paper.jpg"
    cv2.imwrite(str(p), np.full((300, 400, 3), (200, 205, 205), np.uint8))
    r = predict_spad(p)
    assert r["spad"] is None and r["ok"] is False and r["qc"]["segmentation_failure"] is True
