"""Phase 3B: verify the one-time locked test evaluation outputs (read-only; nothing is fit here).

These tests only READ the saved evaluation outputs; they never feed test data to any training
or development code.
"""

import ast
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from leaf_health.config import PROJECT_ROOT
from leaf_health.data.splits import load_split_manifest, manifest_sha256
from leaf_health.models.metrics import regression_metrics

OUT = PROJECT_ROOT / "reports" / "phase3_spad"
METRICS = OUT / "test_metrics_svr_rbf.json"
PREDS = OUT / "test_predictions_svr_rbf.csv"


@pytest.fixture(scope="module")
def res():
    if not (METRICS.exists() and PREDS.exists()):
        pytest.fail("Phase 3B outputs missing — run scripts/phase3b_test_eval.py (one-time)")
    return json.loads(METRICS.read_text()), pd.read_csv(PREDS)


def test_exactly_the_63_locked_test_ids_with_finite_predictions(res):
    _, d = res
    m = load_split_manifest()
    assert len(d) == 63 and d.id.is_unique
    assert set(d.id) == set(m.id[m.split == "test"])
    assert np.isfinite(d.y_pred).all() and np.isfinite(d.y_pred_e2e).all()


def test_e2e_predict_spad_matches_feature_table(res):
    meta, d = res
    assert not d.segmentation_failure.any()
    assert (d.y_pred_e2e - d.y_pred).abs().max() <= meta["parity"]["atol"] == 1e-3
    assert meta["parity"]["all_within_tol"] is True


def test_reported_metrics_match_saved_predictions(res):
    meta, d = res
    m = regression_metrics(d.y_true, d.y_pred)
    for k in ("n", "mae", "rmse", "r2", "max_error", "bias"):
        assert meta["test_metrics"]["overall"][k] == pytest.approx(m[k])
    s = meta["test_metrics"]
    assert s["low_var"]["n"] + s["high_var"]["n"] == 63
    b = meta["bootstrap_ci95"]
    assert b["n_resamples"] == 5000
    assert b["mae_ci95"][0] < m["mae"] < b["mae_ci95"][1]


def test_frozen_model_unchanged_since_evaluation(res):
    meta, _ = res
    assert all(c["passed"] for c in meta["integrity_checks"]) and len(meta["integrity_checks"]) >= 10
    h = meta["sha256"]
    sha = lambda p: hashlib.sha256((PROJECT_ROOT / p).read_bytes()).hexdigest()  # noqa: E731
    assert sha("models/tabular_svr_rbf.joblib") == h["tabular_svr_rbf.joblib"]
    assert sha("models/spad_candidate.json") == h["spad_candidate.json"]
    assert manifest_sha256() == h["coffee_splits.csv"]


def _unlock_calls(path) -> int:
    """Number of real calls passing allow_test=True (docstrings/messages mentioning it don't count)."""
    tree = ast.parse(path.read_text())
    return sum(1 for n in ast.walk(tree) if isinstance(n, ast.Call) for k in n.keywords
               if k.arg == "allow_test" and isinstance(k.value, ast.Constant) and k.value.value is True)


def test_test_unlock_confined_to_phase3b_script():
    files = list((PROJECT_ROOT / "src").rglob("*.py")) + list((PROJECT_ROOT / "scripts").glob("*.py"))
    calls = {f.name: c for f in files if (c := _unlock_calls(f))}
    assert calls == {"phase3b_test_eval.py": 1}, calls


@pytest.mark.dataset
def test_live_predict_spad_reproduces_saved_test_prediction(res):
    from leaf_health.config import get_dataset
    from leaf_health.models.predict import predict_spad
    _, d = res
    row = d.iloc[0]
    r = predict_spad(get_dataset("coffee").path("images_dir") / f"{row.id}.jpg")
    assert r["spad"] == pytest.approx(row.y_pred_e2e, abs=1e-9)
