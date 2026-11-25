"""Phase 5: end-to-end report pipeline + Streamlit UI.

Offline tests use mocked gate results (fast, no models). Integration tests need the dataset and
the cached pretrained weights (skipped otherwise).
"""

import ast
import hashlib
import json
import py_compile
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from leaf_health.config import PROJECT_ROOT
from leaf_health.pipeline import NOT_ENABLED
from leaf_health.pipeline import report as R
from leaf_health.pipeline import visuals as VIS
from leaf_health.validation import leaf_detector as D
from leaf_health.validation import leaf_validator as V

APP = PROJECT_ROOT / "app" / "streamlit_app.py"
PHASE5_FILES = [*sorted((PROJECT_ROOT / "src/leaf_health/pipeline").glob("*.py")), APP]
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
WEIGHTS_CACHED = all((HF_HUB / f"models--{m.replace('/', '--')}").exists() for m in (D.MODEL_ID, V.MODEL_ID))
needs_weights = pytest.mark.skipif(not WEIGHTS_CACHED, reason="pretrained weights not in the local HF cache")

# Phase 4A validation sources as committed (d14cf46); Phase 1-3B sources are pinned in test_phase4a_gate.py.
FROZEN_VALIDATION_SHA256 = {
    "src/leaf_health/validation/__init__.py": "d7fda886890d163d525a73dfe71f5345546d488891ea58038201f8174d24c66c",
    "src/leaf_health/validation/gated_spad.py": "fd24951e0b2770adf618ef20ced8c57cd76f0a12e179e0d0b5a3123aa1896472",
    "src/leaf_health/validation/leaf_detector.py": "5c1b98db22d2783df5b0ebb28b103a45fd06020790bf9cf24dfb3e00a115aec4",
    "src/leaf_health/validation/leaf_validator.py": "7dd75a069678fa762d9f5e4b87d75bd35e5154b109943682992d90eaf69d886e",
}


def sha(p) -> str:
    return hashlib.sha256((PROJECT_ROOT / p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- mocked gate results

def _det(found=True):
    return D.summarize_detections([[10, 20, 300, 200]] if found else [], [0.92] if found else [],
                                  ["a plant leaf"] if found else [], (400, 300))


def _val(decision="ACCEPT_REAL_LEAF", margin=-1.5):
    real = 0.0
    return V.decide(np.array([real, real - margin, -9.0, -6.0])) if decision == "ACCEPT_REAL_LEAF" else \
        V.decide(np.array([-5.0, -4.0, -9.0, 2.0])) if decision == "REJECT_NON_LEAF" else \
        V.decide(np.array([0.0, 6.0, -9.0, -9.0]))


def _spad(value=45.0, **qc):
    q = {"segmentation_flags": [], "mask_coverage": 0.4, "segmentation_failure": value is None,
         "n_features_out_of_train_range": 0, "features_out_of_train_range": [],
         "prediction_outside_train_target_range": False, "finite": True} | qc
    return {"spad": value, "model": "svr_rbf", "ok": value is not None, "qc": q}


def gate(stage=None, decision="ACCEPT_REAL_LEAF", spad=45.0, crop=False, **qc):
    if stage == "detection":
        return {"accepted": False, "rejection_stage": "detection", "detection": _det(False), "validation": None,
                "spad_result": None, "out_of_domain_crop_warning": False}
    if stage == "validation":
        return {"accepted": False, "rejection_stage": "validation", "detection": _det(), "validation": _val(decision),
                "spad_result": None, "out_of_domain_crop_warning": False}
    return {"accepted": True, "rejection_stage": None, "detection": _det(), "validation": _val(),
            "spad_result": _spad(spad, **qc), "out_of_domain_crop_warning": crop}


# ---------------------------------------------------------------- schema & serialisation

TOP_KEYS = {"report_version", "timestamp_utc", "input_filename", "accepted", "rejection_stage", "rejection_reason",
            "detection", "validation", "spad_estimation", "unenabled_modules", "pipeline_coverage", "scientific_caveats"}


def test_report_schema_accepted():
    r = R.build_report(gate(), "leaf.jpg", timestamp_utc="2026-01-01T00:00:00+00:00")
    assert TOP_KEYS <= set(r) and r["accepted"] and r["rejection_stage"] is None
    assert {"primary_box", "primary_score", "box_area_fraction", "model_id"} <= set(r["detection"])
    assert {"decision", "real_leaf_score", "fake_leaf_score", "drawing_score", "non_leaf_score",
            "real_vs_fake_margin", "thresholds", "model_id"} <= set(r["validation"])
    s = r["spad_estimation"]
    assert s["spad"] == 45.0 and s["model"] == "svr_rbf" and s["out_of_domain_crop_warning"] is False
    assert s["locked_test_benchmark"] | {} == R.LOCKED_TEST_BENCHMARK
    assert {"mae": 4.56, "rmse": 5.97, "r2": 0.885, "n": 63}.items() <= s["locked_test_benchmark"].items()
    assert s["advisories"] == [] and "qc" in s


def test_locked_benchmark_matches_phase3b_record():
    m = json.loads((PROJECT_ROOT / "reports/phase3_spad/test_metrics_svr_rbf.json").read_text())
    o, ci = m["test_metrics"]["overall"], m["bootstrap_ci95"]["mae_ci95"]
    b = R.LOCKED_TEST_BENCHMARK
    assert (b["mae"], b["rmse"], b["r2"], b["n"]) == (round(o["mae"], 2), round(o["rmse"], 2), round(o["r2"], 3), o["n"])
    assert b["mae_ci95"] == [round(ci[0], 2), round(ci[1], 2)]


def test_json_roundtrip_and_markdown():
    for g in (gate(), gate("detection"), gate("validation", "REJECT_FAKE_LEAF")):
        r = R.build_report(g, "x.png")
        assert json.loads(R.report_to_json(r)) == json.loads(json.dumps(r))
        md = R.report_to_markdown(r)
        for h in ("# Leaf Analysis Report", "## SPAD chlorophyll estimate", "## Pipeline coverage", "## Scientific caveats"):
            assert h in md
    assert "45.0 SPAD" in R.report_to_markdown(R.build_report(gate(), "x.png"))


def test_json_handles_numpy_values():
    r = R.build_report(gate(), "x.png")
    r["extra"] = {"a": np.float32(1.5), "b": np.int64(3), "c": np.arange(2)}
    assert json.loads(R.report_to_json(r))["extra"] == {"a": 1.5, "b": 3, "c": [0, 1]}


# ---------------------------------------------------------------- rejection => no SPAD

def test_rejected_at_detection_has_no_spad():
    r = R.build_report(gate("detection"), "x.png")
    assert not r["accepted"] and r["rejection_stage"] == "detection"
    assert r["spad_estimation"] is None and r["validation"] is None and "No leaf detected" in r["rejection_reason"]


@pytest.mark.parametrize("decision", ["REJECT_FAKE_LEAF", "REJECT_NON_LEAF"])
def test_rejected_at_validation_has_no_spad(decision):
    r = R.build_report(gate("validation", decision), "x.png")
    assert not r["accepted"] and r["rejection_stage"] == "validation"
    assert r["spad_estimation"] is None and r["validation"]["decision"] == decision


def test_spad_qc_failure_is_not_reported_as_accepted():
    r = R.build_report(gate(spad=None, reason="segmentation failed: ['empty_mask']"), "x.png")
    assert not r["accepted"] and r["rejection_stage"] == "spad_qc"
    assert r["spad_estimation"]["spad"] is None and r["spad_estimation"]["advisories"] == []


# ---------------------------------------------------------------- advisories

@pytest.mark.parametrize("spad,low,high", [(12.0, True, False), (19.99, True, False), (20.0, False, False),
                                           (45.0, False, False), (58.0, False, False), (58.01, False, True), (66.0, False, True)])
def test_extremity_advisory_thresholds(spad, low, high):
    adv = R.spad_advisories(spad, {}, False)
    assert any("SPAD < 20" in a for a in adv) is low
    assert any("SPAD > 58" in a for a in adv) is high
    assert all("regression toward the mean" in a for a in adv)


def test_qc_and_crop_advisories():
    r = R.build_report(gate(crop=True, prediction_outside_train_target_range=True, n_features_out_of_train_range=3), "x.png")
    s = r["spad_estimation"]
    assert s["out_of_domain_crop_warning"] is True
    text = " ".join(s["advisories"])
    assert "Out-of-domain" in text and "outside the SPAD range" in text and "3 image feature(s)" in text


# ---------------------------------------------------------------- no fabricated outputs

def test_all_unbuilt_modules_not_enabled():
    expected = {"species_identification", "health_classification", "nutrient_deficiency",
                "remedy_recommendation", "environmental_sensors"}
    for g in (gate(), gate("detection"), gate("validation", "REJECT_FAKE_LEAF")):
        r = R.build_report(g, "x.png")
        assert set(r["unenabled_modules"]) == expected
        assert all(v["status"] == NOT_ENABLED and v["reason"] for v in r["unenabled_modules"].values())


def test_report_contains_no_verdicts():
    r = R.build_report(gate(spad=12.0), "x.png")
    # disclaimer-only sections are excluded from the scan; the SPAD disclaimer is checked explicitly
    note = r["spad_estimation"].pop("interpretation_note")
    assert note.startswith("Numeric chlorophyll-meter estimate only. No health")
    allowed = {"unenabled_modules", "pipeline_coverage", "scientific_caveats"}
    body = json.dumps({k: v for k, v in r.items() if k not in allowed}).lower()
    for pat in (r"\bunhealthy\b", r"\bhealthy\b", r"\bdeficient\b", r"\bdisease[d]?\b", r"\bspecies\b", r"\bremed(y|ies)\b",
                r"\bnitrogen\b", r"\bfertili[sz]"):
        assert not re.search(pat, body), pat
    assert "health_status" not in body and "diagnosis" not in body


# ---------------------------------------------------------------- visuals (synthetic)

def _synthetic_leaf():
    img = np.full((300, 400, 3), 225, np.uint8)
    cv2.ellipse(img, (200, 150), (140, 70), 0, 0, 360, (50, 130, 40), -1)
    return img


def test_detection_overlay_draws_without_mutating_input():
    img = _synthetic_leaf()
    before = img.copy()
    out = VIS.detection_overlay(img, [60, 80, 340, 220], 0.9)
    assert np.array_equal(img, before) and out.shape == img.shape and out.dtype == np.uint8
    assert not np.array_equal(out, img)
    assert np.array_equal(VIS.detection_overlay(img, None), img)


def test_segmentation_overlay_and_png():
    ov, info = VIS.segmentation_overlay(_synthetic_leaf())
    assert ov.shape == (300, 400, 3) and 0.2 < info["mask_coverage"] < 0.4
    png = VIS.to_png_bytes(ov)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR).shape == (300, 400, 3)


def test_analyze_with_visuals_mocked(monkeypatch, tmp_path):
    import leaf_health.validation.gated_spad as G
    p = tmp_path / "leaf.png"
    cv2.imwrite(str(p), cv2.cvtColor(_synthetic_leaf(), cv2.COLOR_RGB2BGR))
    monkeypatch.setattr(G, "detect_validate_and_predict_spad", lambda *a, **k: gate("validation", "REJECT_NON_LEAF"))
    r, v = R.analyze_leaf_with_visuals(p, input_filename="upload.png")
    assert r["input_filename"] == "upload.png" and r["spad_estimation"] is None and r["segmentation"] is None
    assert v["segmentation_overlay"] is None and v["detection_overlay"].shape == (300, 400, 3)
    monkeypatch.setattr(G, "detect_validate_and_predict_spad", lambda *a, **k: gate())
    r, v = R.analyze_leaf_with_visuals(p)
    assert r["accepted"] and v["segmentation_overlay"].shape == (300, 400, 3) and r["segmentation"]["mask_coverage"] > 0.2
    json.loads(R.report_to_json(r))


# ---------------------------------------------------------------- app & guards

def test_streamlit_app_compiles_and_parses():
    py_compile.compile(str(APP), doraise=True)
    tree = ast.parse(APP.read_text())
    mains = [n for n in tree.body if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test)]
    assert mains, "UI must only render under `if __name__ == '__main__'`"


def test_app_and_pipeline_import_without_loading_models():
    code = ("import importlib.util, sys; sys.path.insert(0, 'src'); "
            "import leaf_health.pipeline.report, leaf_health.pipeline.visuals; "
            "s = importlib.util.spec_from_file_location('app_mod', 'app/streamlit_app.py'); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "print('transformers' in sys.modules, hasattr(m, 'main'))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=PROJECT_ROOT,
                         env={"PATH": "/usr/bin:/bin", "HF_HUB_OFFLINE": "1"}, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "False True"


def test_app_initial_render_without_image():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert any("Upload a leaf photo" in i.value for i in at.info)
    assert at.toggle[0].value is False and at.selectbox[0].value == "cpu"


def test_phase5_code_never_unlocks_test():
    for f in PHASE5_FILES:
        tree = ast.parse(f.read_text())
        assert not [k for n in ast.walk(tree) if isinstance(n, ast.Call) for k in n.keywords if k.arg == "allow_test"], f.name


def test_frozen_phase4a_validation_code_unchanged():
    assert {p: sha(p) for p in FROZEN_VALIDATION_SHA256} == FROZEN_VALIDATION_SHA256


def test_frozen_model_split_and_features_unchanged():
    rec = json.loads((PROJECT_ROOT / "reports/phase3_spad/test_metrics_svr_rbf.json").read_text())["sha256"]
    assert sha("models/tabular_svr_rbf.joblib") == rec["tabular_svr_rbf.joblib"]
    assert sha("models/spad_candidate.json") == rec["spad_candidate.json"]
    assert sha("data/processed/coffee_splits.csv") == rec["coffee_splits.csv"]
    assert sha("data/processed/coffee_features.csv") == rec["coffee_features.csv"]


# ---------------------------------------------------------------- integration (real models, TRAIN leaf)

@pytest.mark.dataset
@needs_weights
def test_integration_analyze_leaf_matches_predict_spad():
    from leaf_health.config import get_dataset
    from leaf_health.models.predict import predict_spad
    p = get_dataset("coffee").path("images_dir") / "cof_1.jpg"          # TRAIN leaf
    r, v = R.analyze_leaf_with_visuals(p)
    assert r["accepted"] and r["validation"]["decision"] == "ACCEPT_REAL_LEAF"
    assert r["spad_estimation"]["spad"] == predict_spad(p)["spad"]
    assert r["spad_estimation"]["qc"] == predict_spad(p)["qc"]
    h, w = v["input"].shape[:2]
    for k in ("detection_overlay", "segmentation_overlay"):
        assert v[k].shape == (h, w, 3) and v[k].dtype == np.uint8
    assert not np.array_equal(v["detection_overlay"], v["input"])
    assert r["segmentation"]["mask_coverage"] == r["spad_estimation"]["qc"]["mask_coverage"]
    json.loads(R.report_to_json(r))


@pytest.mark.dataset
@needs_weights
def test_integration_app_sample_flow():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    at.button[0].click().run()                                          # "Sample cof_1" (TRAIN)
    assert not at.exception
    assert at.success and "Accepted" in at.success[0].value
    assert at.metric[0].value not in ("—", "")
