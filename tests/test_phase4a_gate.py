"""Phase 4A: leaf detector / validator / gated SPAD wrapper.

Offline unit tests (mocked; no model download) + integration tests that need the cached
Hugging Face weights (skipped if absent) + frozen-artefact integrity checks.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from leaf_health.config import PROJECT_ROOT
from leaf_health.validation import UNVERIFIED, gated_spad
from leaf_health.validation import leaf_detector as D
from leaf_health.validation import leaf_validator as V

# SHA-256 of the frozen Phase 1-3B prediction / preprocessing code, recorded at the start of Phase 4A
# (identical to git HEAD 2688cbc). Any edit to these files must fail this suite.
FROZEN_SOURCE_SHA256 = {
    "src/leaf_health/models/__init__.py": "28535c3b7c399baa4de6d6e237f7408f64085de5e8a1813b14bf4dc96b6184be",
    "src/leaf_health/models/cnn.py": "02d768b6b6eb7e9109cf213c5e2a5d7ee8a7ad0ec0d985cf5506808b32b49831",
    "src/leaf_health/models/data.py": "b12bf5c74d222b4b5036812ebba26e82b77173a9e1d6767ec11db084bc58ce1a",
    "src/leaf_health/models/metrics.py": "1238ac7f3bc698e2607a19cb824c70f6847f0bd47a5113dcc1922b9fc0bce0ba",
    "src/leaf_health/models/predict.py": "782194dbdcd3dda7257156fc9f41806915e665f187e562b3b48c57b209a1d695",
    "src/leaf_health/models/tabular.py": "a6367fc5d246ec76430eb833040ecfb613cf12ee15dba021fa58fb17f8c75666",
    "src/leaf_health/preprocessing/__init__.py": "84175f5192926e4947c65757b834dc825fe2f02599b57a6e5a5ab47e055231d5",
    "src/leaf_health/preprocessing/io.py": "3e46d8e820f9530447ae0ed65ca93f06ffc7f8bc2e30082083b31de4babf13b3",
    "src/leaf_health/preprocessing/segmentation.py": "01bb418ffbb3624adc29a476ad5c9a04eadfcb2891b754fa7a3f52702952bf7c",
}
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
WEIGHTS_CACHED = all((HF_HUB / f"models--{m.replace('/', '--')}").exists() for m in (D.MODEL_ID, V.MODEL_ID))
needs_weights = pytest.mark.skipif(not WEIGHTS_CACHED, reason="pretrained weights not in the local HF cache")


def sha(p) -> str:
    return hashlib.sha256((PROJECT_ROOT / p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- frozen artefacts untouched

def test_frozen_prediction_and_preprocessing_code_unchanged():
    assert {p: sha(p) for p in FROZEN_SOURCE_SHA256} == FROZEN_SOURCE_SHA256


def test_phase3b_frozen_model_and_manifest_hashes_unchanged():
    rec = json.loads((PROJECT_ROOT / "reports/phase3_spad/test_metrics_svr_rbf.json").read_text())["sha256"]
    assert sha("models/tabular_svr_rbf.joblib") == rec["tabular_svr_rbf.joblib"]
    assert sha("models/spad_candidate.json") == rec["spad_candidate.json"]
    assert sha("data/processed/coffee_splits.csv") == rec["coffee_splits.csv"]
    assert sha("data/processed/coffee_features.csv") == rec["coffee_features.csv"]


def test_gate_delegates_to_the_frozen_predict_spad():
    src = (PROJECT_ROOT / "src/leaf_health/validation/gated_spad.py").read_text()
    assert "from leaf_health.models.predict import predict_spad" in src


def test_phase4a_code_never_unlocks_test():
    files = list((PROJECT_ROOT / "src/leaf_health/validation").glob("*.py")) + list((PROJECT_ROOT / "scripts").glob("phase4a_*.py"))
    assert files and not [f.name for f in files if "allow_test" in f.read_text()]


def test_importing_validation_does_not_load_transformers():
    code = ("import sys; import leaf_health.validation.gated_spad, leaf_health.validation.leaf_detector, "
            "leaf_health.validation.leaf_validator; print('transformers' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={"PYTHONPATH": str(PROJECT_ROOT / "src"), "PATH": "/usr/bin:/bin"})
    assert out.stdout.strip() == "False"


# ---------------------------------------------------------------- crop clamping

def test_crop_pads_and_clamps_inside_image():
    img = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(100, 200, 3)
    c = D.crop_detected_leaf(img, [50, 20, 150, 70], pad_fraction=0.1)   # pad 10 px x, 5 px y
    assert c.shape == (60, 120, 3)
    assert np.array_equal(c, img[15:75, 40:160]) and c.flags["C_CONTIGUOUS"]


def test_crop_clamps_at_borders_and_handles_reversed_or_outside_coords():
    img = np.zeros((100, 200, 3), np.uint8)
    assert D.padded_box([-30, -10, 250, 130], img.shape, 0.08) == (0, 0, 200, 100)
    assert D.padded_box([150, 70, 50, 20], img.shape, 0.0) == (50, 20, 150, 70)       # reversed corners
    assert D.crop_detected_leaf(img, [190.4, 90.2, 199.9, 99.6], 0.0).shape == (10, 10, 3)


@pytest.mark.parametrize("box", [None, [1, 2, 3], [300, 300, 400, 400], [10, 10, 10, 10], [0, 0, np.nan, 5]])
def test_crop_rejects_invalid_boxes(box):
    with pytest.raises(ValueError):
        D.crop_detected_leaf(np.zeros((100, 200, 3), np.uint8), box)


def test_crop_rejects_negative_padding():
    with pytest.raises(ValueError):
        D.padded_box([0, 0, 10, 10], (100, 100, 3), -0.1)


# ---------------------------------------------------------------- detector decision logic

def test_summarize_picks_highest_score_and_filters_threshold():
    r = D.summarize_detections([[0, 0, 10, 10], [10, 10, 60, 60], [0, 0, 100, 100]], [0.5, 0.9, 0.2],
                               ["a plant leaf"] * 3, (100, 100), box_threshold=0.35)
    assert r["leaf_detected"] and r["num_detections"] == 2
    assert r["primary_box"] == [10, 10, 60, 60] and r["primary_score"] == 0.9
    assert r["box_area_fraction"] == pytest.approx(0.25)
    assert r["model_id"] == D.MODEL_ID and r["thresholds"]["box_threshold"] == 0.35
    json.dumps(r)


def test_summarize_tie_breaks_on_area_and_clips_to_image():
    r = D.summarize_detections([[0, 0, 10, 10], [-20, -20, 150, 80]], [0.8, 0.8], ["a", "b"], (100, 100))
    assert r["primary_box"] == [0, 0, 100, 80] and r["box_area_fraction"] == pytest.approx(0.8)


def test_summarize_no_detection():
    r = D.summarize_detections([[0, 0, 10, 10]], [0.1], ["a plant leaf"], (100, 100))
    assert r == r | {"leaf_detected": False, "num_detections": 0, "primary_box": None, "primary_score": None,
                     "box_area_fraction": 0.0, "all_detections": []}


def test_prompt_normalisation_and_device_guard():
    assert D.normalise_prompt("  A Plant Leaf ") == "a plant leaf."
    assert D.normalise_prompt("a plant leaf.") == "a plant leaf."
    with pytest.raises(ValueError):
        D.resolve_device("cuda")


# ---------------------------------------------------------------- validator decision logic

def _logits(real, fake, drawing, non):
    return np.array([real, fake, drawing, non], float)


def test_validator_accepts_real_leaf():
    r = V.decide(_logits(2.0, 1.0, -8.0, -5.0))
    assert r["is_valid_leaf"] and r["decision"] == "ACCEPT_REAL_LEAF"
    assert r["real_vs_fake_margin"] == pytest.approx(1.0)
    assert sum(r[f"{c}_score"] for c in V.CATEGORIES) == pytest.approx(1.0, abs=1e-5)
    assert [s["prompt"] for s in r["all_prompt_scores"]] == [V.PROMPTS[c] for c in V.CATEGORIES]
    json.dumps(r)


def test_validator_fake_needs_margin_below_threshold():
    thr = V.FAKE_MARGIN_THRESHOLD
    # fake logit larger than real (argmax would say fake) but margin above the calibrated threshold -> accept
    assert V.decide(_logits(0.0, -thr - 0.5, -9, -9))["decision"] == "ACCEPT_REAL_LEAF"
    r = V.decide(_logits(0.0, -thr + 0.5, -9, -9))
    assert r["decision"] == "REJECT_FAKE_LEAF" and not r["is_valid_leaf"]
    assert V.decide(_logits(0.0, 1.0, -9, -9), {"fake_margin_threshold": 0.0})["decision"] == "REJECT_FAKE_LEAF"


def test_validator_rejects_drawing_and_non_leaf():
    assert V.decide(_logits(-5, -4, 1.0, -3))["decision"] == "REJECT_DRAWING"
    assert V.decide(_logits(-5, -4, -6, 0.5))["decision"] == "REJECT_NON_LEAF"
    # leaf evidence pooled over real+fake (logsumexp) beats a slightly larger single non-leaf logit
    assert V.decide(_logits(0.0, 0.0, -9, 0.5))["stage1_winner"] == "leaf_photo"


def test_validator_rejects_bad_logits():
    for bad in ([1, 2, 3], [1, 2, 3, np.nan]):
        with pytest.raises(ValueError):
            V.decide(bad)


def test_validator_thresholds_document_unverified_fake_rejection():
    assert V.DEFAULT_THRESHOLDS["fake_rejection_capability"] == UNVERIFIED


# ---------------------------------------------------------------- gated wrapper (mocked)

def _det(found=True):
    return D.summarize_detections([[10, 10, 90, 60]] if found else [], [0.9] if found else [], ["a plant leaf"] if found else [], (100, 80))


def _val(ok=True, decision=None):
    return {"is_valid_leaf": ok, "decision": decision or ("ACCEPT_REAL_LEAF" if ok else "REJECT_FAKE_LEAF")}


@pytest.fixture
def img(tmp_path):
    p = tmp_path / "x.png"
    cv2.imwrite(str(p), np.full((80, 100, 3), 200, np.uint8))
    return p


@pytest.fixture
def spy(monkeypatch):
    calls = []

    def fake_predict(path):
        calls.append(Path(path))
        return {"spad": 42.0, "ok": True, "qc": {}, "_shape": cv2.imread(str(path)).shape}
    monkeypatch.setattr(gated_spad, "_spad", fake_predict)
    return calls


def test_gate_blocks_at_detection(monkeypatch, img, spy):
    monkeypatch.setattr(D, "detect_leaf", lambda *a, **k: _det(False))
    monkeypatch.setattr(V, "validate_leaf", lambda *a, **k: pytest.fail("validator must not run"))
    r = gated_spad.detect_validate_and_predict_spad(img)
    assert r["accepted"] is False and r["rejection_stage"] == "detection"
    assert r["validation"] is None and r["spad_result"] is None and not spy
    json.dumps(r)


def test_gate_blocks_at_validation(monkeypatch, img, spy):
    monkeypatch.setattr(D, "detect_leaf", lambda *a, **k: _det(True))
    seen = {}
    monkeypatch.setattr(V, "validate_leaf", lambda crop, *a, **k: seen.setdefault("shape", crop.shape) and _val(False))
    r = gated_spad.detect_validate_and_predict_spad(img)
    assert r["accepted"] is False and r["rejection_stage"] == "validation"
    assert r["validation"]["decision"] == "REJECT_FAKE_LEAF" and r["spad_result"] is None and not spy
    assert seen["shape"][:2] == (58, 94)  # validator saw the padded detector crop, not the full image


def test_gate_accept_passes_original_path_to_frozen_predictor(monkeypatch, img, spy):
    monkeypatch.setattr(D, "detect_leaf", lambda *a, **k: _det(True))
    monkeypatch.setattr(V, "validate_leaf", lambda *a, **k: _val(True))
    r = gated_spad.detect_validate_and_predict_spad(img)
    assert r["accepted"] and r["rejection_stage"] is None and r["spad_result"]["spad"] == 42.0
    assert spy == [img] and r["out_of_domain_crop_warning"] is False
    assert r["caveats"]["fake_leaf_rejection"] == UNVERIFIED


def test_gate_crop_mode_flags_out_of_domain(monkeypatch, img, spy):
    monkeypatch.setattr(D, "detect_leaf", lambda *a, **k: _det(True))
    monkeypatch.setattr(V, "validate_leaf", lambda *a, **k: _val(True))
    r = gated_spad.detect_validate_and_predict_spad(img, use_detector_crop=True)
    assert r["accepted"] and r["out_of_domain_crop_warning"] is True
    assert spy[0] != img and spy[0].suffix == ".png" and not spy[0].exists()   # temp crop cleaned up
    assert r["spad_result"]["_shape"][:2] == (58, 94)


# ---------------------------------------------------------------- integration (real pretrained models)

@pytest.mark.dataset
@needs_weights
def test_integration_real_train_leaf_detected_accepted_and_spad_unchanged():
    from leaf_health.config import get_dataset
    from leaf_health.models.predict import predict_spad
    p = get_dataset("coffee").path("images_dir") / "cof_1.jpg"     # a TRAIN leaf
    r = gated_spad.detect_validate_and_predict_spad(p)
    assert r["detection"]["leaf_detected"] and r["detection"]["primary_score"] > 0.5
    assert r["validation"]["decision"] == "ACCEPT_REAL_LEAF"
    assert r["accepted"] and r["spad_result"] == predict_spad(p)    # gating does not alter the SPAD output
    json.dumps(r)


@needs_weights
def test_integration_blank_paper_rejected_deterministically(tmp_path):
    p = tmp_path / "blank.png"
    cv2.imwrite(str(p), np.full((768, 1024, 3), (205, 205, 200), np.uint8))
    a = gated_spad.detect_validate_and_predict_spad(p)
    b = gated_spad.detect_validate_and_predict_spad(p)
    assert a["accepted"] is False and a["spad_result"] is None
    assert a["rejection_stage"] in {"detection", "validation"}
    assert a == b
