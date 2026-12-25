"""Phase 4B: BRACOL split lock, stress classifier, pipeline + Streamlit integration with grounded remedies.

Model-dependent tests are skipped when the (git-ignored) checkpoint is absent; dataset-dependent ones when
data/raw/bracol is absent. Never unlocks the BRACOL or coffee-SPAD test split.
"""

from __future__ import annotations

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
import pandas as pd
import pytest

from leaf_health.config import PROJECT_ROOT, get_dataset
from leaf_health.data import bracol as B
from leaf_health.data.splits import TestSetLockedError, get_split_ids
from leaf_health.pipeline import NOT_ENABLED
from leaf_health.pipeline import report as R

APP = PROJECT_ROOT / "app" / "streamlit_app.py"
CKPT = PROJECT_ROOT / "models" / "bracol_health_best.pt"
CANDIDATE = PROJECT_ROOT / "models" / "bracol_health_candidate.json"
TEST_METRICS = PROJECT_ROOT / "reports" / "phase4b_health" / "test_metrics.json"
HAS_MODEL = CKPT.exists() and CANDIDATE.exists()
HAS_BRACOL = (PROJECT_ROOT / "data/raw/bracol").exists()
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="BRACOL checkpoint not trained/present")
needs_bracol = pytest.mark.skipif(not HAS_BRACOL, reason="BRACOL raw data not present")

PHASE4B_FILES = [PROJECT_ROOT / "src/leaf_health/data/bracol.py",
                 *sorted((PROJECT_ROOT / "src/leaf_health/health").glob("*.py")),
                 *sorted((PROJECT_ROOT / "scripts").glob("phase4b_*.py")),
                 *sorted((PROJECT_ROOT / "src/leaf_health/pipeline").glob("*.py")), APP]
FROZEN_VALIDATION_SHA256 = {
    "src/leaf_health/validation/__init__.py": "d7fda886890d163d525a73dfe71f5345546d488891ea58038201f8174d24c66c",
    "src/leaf_health/validation/gated_spad.py": "fd24951e0b2770adf618ef20ced8c57cd76f0a12e179e0d0b5a3123aa1896472",
    "src/leaf_health/validation/leaf_detector.py": "5c1b98db22d2783df5b0ebb28b103a45fd06020790bf9cf24dfb3e00a115aec4",
    "src/leaf_health/validation/leaf_validator.py": "7dd75a069678fa762d9f5e4b87d75bd35e5154b109943682992d90eaf69d886e",
}
FROZEN_REMEDY_SHA256 = {
    "src/leaf_health/remedies/__init__.py": "12b0c366a846e43eee7ec263a9d9667196c2fffb9a51f7dad986c099cbf3d53d",
    "src/leaf_health/remedies/lookup.py": "ae84bdb58291152a998119189a88a418225c0517f63775ca81689790b60fdc31",
    "src/leaf_health/remedies/knowledge_base.json": "3290614cb0323cc89f3bdb9c062e177c2ed7310c457a2197f6b8dd812424c0de",
}


def sha(p) -> str:
    return hashlib.sha256((PROJECT_ROOT / p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- BRACOL split & lock

def test_bracol_config_is_honest():
    cfg = get_dataset("bracol")
    assert cfg["licence"] == "PENDING_VERIFICATION" and cfg["empty_label_meaning"] == "UNVERIFIED"
    assert tuple(cfg["classes"]) == B.LABELS
    assert "data/raw/*" in (PROJECT_ROOT / ".gitignore").read_text().splitlines()


def test_bracol_manifest_locked_and_leakage_free():
    meta = json.loads(B.META_PATH.read_text())
    assert meta["test_locked"] is True and B.manifest_sha256() == meta["manifest_sha256"]
    m = B.load_bracol_manifest()
    assert len(m) == 1744 and m.leaf_id.is_unique and m.sha256.is_unique
    assert m.split.value_counts().to_dict() == meta["counts"] == {"train": 1221, "val": 262, "test": 261}
    assert (m.groupby("group_id").split.nunique() == 1).all()          # no physical leaf crosses splits
    assert m[m.leaf_id.isin(["758", "759"])].split.nunique() == 1        # the known same-leaf pair
    ycols = [f"y_{k}" for k in B.LABELS]
    assert ((m[ycols].sum(axis=1) == 0).astype(int) == m[B.NO_SYMPTOM]).all()
    for k in B.LABELS:
        assert ((m[f"n_boxes_{k}"] > 0).astype(int) == m[f"y_{k}"]).all()
    prev = m.groupby("split")[ycols + [B.NO_SYMPTOM]].mean()
    assert (prev.max() - prev.min()).max() < 0.03                        # stratified


def test_bracol_test_split_is_locked():
    with pytest.raises(TestSetLockedError):
        B.get_bracol_split("test")
    with pytest.raises(ValueError):
        B.get_bracol_split("holdout")
    assert len(B.get_bracol_split("train")) == 1221 and len(B.get_bracol_split("val")) == 262


def test_coffee_spad_test_split_still_locked():
    with pytest.raises(TestSetLockedError):
        get_split_ids("test")


def _unlock_calls(files, kw):
    calls = []
    for f in files:
        for n in ast.walk(ast.parse(f.read_text())):
            if isinstance(n, ast.Call):
                calls += [f.name for k in n.keywords
                          if k.arg == kw and isinstance(k.value, ast.Constant) and k.value.value is True]
    return calls


def test_only_the_one_time_script_unlocks_bracol_test_and_nothing_unlocks_coffee_test():
    files = [*(PROJECT_ROOT / "src").rglob("*.py"), *(PROJECT_ROOT / "scripts").glob("*.py"), APP]
    assert _unlock_calls(files, "allow_bracol_test") == ["phase4b_03_bracol_test_eval.py"]
    for f in PHASE4B_FILES:
        assert "allow_test" not in f.read_text(), f.name


@needs_bracol
def test_manifest_matches_raw_files_byte_for_byte():
    m = B.load_bracol_manifest()
    for _, r in m.sample(25, random_state=0).iterrows():
        assert hashlib.sha256(B.image_path(r).read_bytes()).hexdigest() == r.sha256


# ---------------------------------------------------------------- preprocessing

def test_prepare_image_geometry_only():
    from leaf_health.health.dataset import CACHE_HW, prepare_image
    land = np.zeros((100, 200, 3), np.uint8)
    land[:] = (10, 120, 30)
    out = prepare_image(land)
    assert out.shape == (*CACHE_HW, 3) and out.dtype == np.uint8
    assert np.array_equal(out[CACHE_HW[0] // 2, CACHE_HW[1] // 2], [10, 120, 30])      # colour untouched
    portrait = np.full((400, 300, 3), 220, np.uint8)
    portrait[150:250, 100:200] = (40, 140, 50)
    out = prepare_image(portrait)
    assert out.shape == (*CACHE_HW, 3)
    assert np.array_equal(out[2, 2], [220, 220, 220])                                    # padded with border colour


# ---------------------------------------------------------------- classifier

@needs_model
def test_candidate_metadata_matches_artifacts():
    c = json.loads(CANDIDATE.read_text())
    assert c["labels"] == list(B.LABELS) and c["checkpoint_sha256"] == sha("models/bracol_health_best.pt")
    assert c["bracol_split_manifest_sha256"] == B.manifest_sha256()
    train_ids = ",".join(sorted(B.get_bracol_split("train").leaf_id, key=int))
    assert c["train_ids_sha256"] == hashlib.sha256(train_ids.encode()).hexdigest()
    assert c["n_train"] == 1221 and c["n_val"] == 262
    assert all(0 < t < 1 for t in c["decision_thresholds"].values())
    assert c["val_metrics_at_0.5"]["macro_f1"] > max(c["baseline_val_macro_f1"].values())
    assert c["remedy_keys"] == B.REMEDY_KEYS
    assert "models/*.pt" in (PROJECT_ROOT / ".gitignore").read_text().splitlines()


@needs_model
@pytest.mark.skipif(not TEST_METRICS.exists(), reason="one-time BRACOL test evaluation not run yet")
def test_one_time_test_metrics_recorded_for_this_checkpoint():
    t = json.loads(TEST_METRICS.read_text())
    assert t["one_time"] is True and t["split"] == "test" and all(t["integrity_checks"].values())
    assert t["sha256"]["checkpoint"] == sha("models/bracol_health_best.pt")
    assert t["sha256"]["candidate_json"] == sha("models/bracol_health_candidate.json")
    assert t["metrics_at_val_tuned_thresholds"]["n"] == 261
    out = subprocess.run([sys.executable, "scripts/phase4b_03_bracol_test_eval.py"], cwd=PROJECT_ROOT,
                         capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "PYTHONPATH": "src"}, timeout=120)
    assert out.returncode == 2 and "REFUSING" in out.stderr                               # never runs twice


def _leaf_rgb():
    img = np.full((300, 600, 3), 215, np.uint8)
    cv2.ellipse(img, (300, 150), (250, 100), 0, 0, 360, (45, 120, 40), -1)
    return img


@needs_model
def test_predict_health_schema_and_consistency(tmp_path):
    from leaf_health.health.predict import predict_health
    r = predict_health(_leaf_rgb())
    assert {"model_id", "predicted_class", "remedy_key", "confidence", "probabilities", "detected_stresses",
            "thresholds", "no_annotated_symptom", "caveats"} <= set(r)
    assert set(r["probabilities"]) == set(B.LABELS) and all(0 <= p <= 1 for p in r["probabilities"].values())
    assert r["predicted_class"] in (*B.LABELS, B.NO_SYMPTOM) and 0 <= r["confidence"] <= 1
    assert "healthy" not in r["predicted_class"].lower()
    det = {d["class"] for d in r["detected_stresses"]}
    assert det == {k for k in B.LABELS if r["probabilities"][k] >= r["thresholds"][k]}
    assert r["no_annotated_symptom"] == (not det) and (r["remedy_key"] is None) == (not det)
    if det:
        assert r["predicted_class"] == max(det, key=r["probabilities"].get)
    assert any("NOT a verified 'healthy'" in c for c in r["caveats"])


@needs_model
def test_predict_health_is_deterministic_and_path_equals_array(tmp_path):
    from leaf_health.health.predict import predict_health
    rgb = _leaf_rgb()
    p = tmp_path / "leaf.png"
    cv2.imwrite(str(p), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    a, b, c = predict_health(rgb), predict_health(rgb), predict_health(p)
    assert a == b and a["probabilities"] == c["probabilities"]


@needs_model
@needs_bracol
def test_predict_health_on_bracol_val_leaves_matches_labels_reasonably():
    from leaf_health.health.predict import predict_health
    va = B.get_bracol_split("val")
    rust = va[(va.y_Rust == 1) & (va.n_labels == 1)].head(3)
    for _, r in rust.iterrows():
        assert predict_health(B.image_path(r))["probabilities"]["Rust"] > 0.3


# ---------------------------------------------------------------- pipeline integration (pure)

def _health(detected=(("Rust", 0.91),), probs=None):
    from leaf_health.data.bracol import REMEDY_KEYS
    thr = {k: 0.5 for k in B.LABELS}
    probs = probs or {k: 0.05 for k in B.LABELS} | dict(detected)
    det = sorted(({"class": k, "remedy_key": REMEDY_KEYS[k], "probability": p, "threshold": 0.5} for k, p in detected),
                 key=lambda d: -d["probability"])
    return {"model_id": "bracol_effnet_b0_multilabel_v1", "predicted_class": det[0]["class"] if det else B.NO_SYMPTOM,
            "remedy_key": det[0]["remedy_key"] if det else None, "confidence": det[0]["probability"] if det else 0.9,
            "confidence_definition": "x", "probabilities": probs, "detected_stresses": det, "thresholds": thr,
            "no_annotated_symptom": not det, "caveats": ["c"], "input_source": "full image"}


@pytest.fixture
def pgate():
    sys.path.insert(0, str(PROJECT_ROOT / "tests"))
    import test_phase5_pipeline as T5
    return T5.gate


def test_build_report_default_is_unchanged_phase5(pgate):
    r = R.build_report(pgate(), "x.png")
    assert "health_classification" not in r and "remedy_advisory" not in r and r["report_version"] == "5.0"
    assert r["unenabled_modules"]["remedy_recommendation"]["status"] == NOT_ENABLED


def test_detected_disease_gets_grounded_remedy(pgate):
    r = R.build_report(pgate(), "x.png", health=_health(), health_enabled=True)
    assert r["report_version"] == "5.1" and r["health_classification"]["predicted_class"] == "Rust"
    ra = r["remedy_advisory"]
    assert ra["input_diagnoses"] == ["rust"] and ra["any_remedy_available"]
    res = ra["results"][0]
    assert res["status"] == "MATCHED_VERIFIED_DISEASE" and res["matched_disease"] == "rust"
    assert res["source_references"] and res["safety_disclaimer"] and res["remedy"]["general_management_classes"]
    assert set(r["unenabled_modules"]) == {"species_identification", "nutrient_deficiency", "environmental_sensors"}
    assert all(v["status"] == NOT_ENABLED for v in r["unenabled_modules"].values())
    mods = [c["module"] for c in r["pipeline_coverage"]]
    assert "Coffee-leaf stress classification (BRACOL EfficientNet-B0)" in mods
    assert "Health classification" not in mods and "Remedy recommendation" not in mods
    md = R.report_to_markdown(r)
    for h in ("## Coffee leaf stress classification (BRACOL)", "## Remedy & management advisory", "Hemileia vastatrix",
              "## SPAD chlorophyll estimate"):
        assert h in md
    assert json.loads(R.report_to_json(r)) == json.loads(json.dumps(r))


def test_multiple_detected_stresses_each_get_a_lookup(pgate):
    r = R.build_report(pgate(), "x.png", health=_health((("Rust", 0.8), ("Phoma", 0.7))), health_enabled=True)
    assert [x["matched_disease"] for x in r["remedy_advisory"]["results"]] == ["rust", "phoma"]


def test_no_annotated_symptom_gets_no_remedy_and_no_healthy_verdict(pgate):
    r = R.build_report(pgate(), "x.png", health=_health(()), health_enabled=True)
    res = r["remedy_advisory"]["results"]
    assert len(res) == 1 and res[0]["status"] == "NO_VERIFIED_DISEASE_DIAGNOSIS" and res[0]["remedy"] is None
    assert r["health_classification"]["predicted_class"] == B.NO_SYMPTOM
    assert not r["remedy_advisory"]["any_remedy_available"]


@pytest.mark.parametrize("stage", ["detection", "validation"])
def test_rejected_input_gets_no_classification_or_remedy(pgate, stage):
    g = pgate(stage, "REJECT_NON_LEAF") if stage == "validation" else pgate(stage)
    r = R.build_report(g, "x.png", health=_health(), health_enabled=True)
    assert r["health_classification"] is None and r["remedy_advisory"] is None
    assert "Not run (input rejected)." in R.report_to_markdown(r)


def test_spad_qc_failure_gets_no_classification(pgate):
    r = R.build_report(pgate(spad=None), "x.png", health=_health(), health_enabled=True)
    assert not r["accepted"] and r["health_classification"] is None and r["remedy_advisory"] is None


def test_remedy_lookup_receives_only_classifier_diagnoses(pgate, monkeypatch):
    import leaf_health.remedies.lookup as L
    seen = []
    real = L.get_remedy
    monkeypatch.setattr(L, "get_remedy", lambda d, **k: seen.append(d) or real(d, **k))
    import leaf_health.remedies as RP
    monkeypatch.setattr(RP, "get_remedy", L.get_remedy, raising=False)
    R.build_report(pgate(spad=12.0), "x.png", health=_health((("Miner", 0.6),)), health_enabled=True)
    R.build_report(pgate(spad=12.0), "x.png", health=_health(()), health_enabled=True)
    assert seen == ["leaf_miner", None]                       # never SPAD, never a 0/1 column value


def test_report_code_never_reads_coffee_health_column():
    src = (PROJECT_ROOT / "src/leaf_health/pipeline/report.py").read_text()
    for f in PHASE4B_FILES:
        t = f.read_text()
        assert "health_label_raw" not in t and "Healthy/Unhealthy" not in t, f.name
    assert "get_remedy(d[\"remedy_key\"]" in src and "get_remedy(None)" in src


@needs_model
def test_analyze_with_visuals_mocked_gate_runs_classifier(monkeypatch, tmp_path, pgate):
    import leaf_health.validation.gated_spad as G
    p = tmp_path / "leaf.png"
    cv2.imwrite(str(p), cv2.cvtColor(_leaf_rgb(), cv2.COLOR_RGB2BGR))
    monkeypatch.setattr(G, "detect_validate_and_predict_spad", lambda *a, **k: pgate())
    r, _ = R.analyze_leaf_with_visuals(p)
    assert r["health_classification"]["model_id"] == "bracol_effnet_b0_multilabel_v1"
    assert r["remedy_advisory"]["results"] and r["health_classification"]["benchmark"]["val_at_tuned_thresholds"]
    r2, _ = R.analyze_leaf_with_visuals(p, use_health=False)
    assert "health_classification" not in r2
    monkeypatch.setattr(G, "detect_validate_and_predict_spad", lambda *a, **k: pgate("detection"))
    r3, _ = R.analyze_leaf_with_visuals(p)
    assert r3["health_classification"] is None and r3["remedy_advisory"] is None


# ---------------------------------------------------------------- app & import safety

def test_app_compiles_and_shows_health_sections():
    py_compile.compile(str(APP), doraise=True)
    src = APP.read_text()
    assert "@st.cache_resource" in src and "TemporaryDirectory" in src and "HF_HUB_OFFLINE" in src
    assert "Coffee leaf stress classification (BRACOL)" in src and "Remedy & management advisory" in src
    assert "safety_disclaimer" in src and "source_references" in src
    assert "leaf_health.remedies" not in src          # remedies reach the UI only via the report


def test_imports_do_not_load_torch_or_transformers():
    code = ("import importlib.util, sys; sys.path.insert(0, 'src'); "
            "import leaf_health.pipeline.report, leaf_health.health, leaf_health.health.predict, "
            "leaf_health.health.dataset, leaf_health.data.bracol; "
            "s = importlib.util.spec_from_file_location('app_mod', 'app/streamlit_app.py'); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "print('torch' in sys.modules, 'transformers' in sys.modules, hasattr(m, 'render_health'))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=PROJECT_ROOT,
                         env={"PATH": "/usr/bin:/bin", "HF_HUB_OFFLINE": "1"}, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "False False True"


def test_app_initial_render_has_health_toggle():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception and len(at.toggle) == 2
    assert at.toggle[0].value is False                       # detector-crop toggle unchanged
    assert at.toggle[1].value is HAS_MODEL


@pytest.mark.dataset
@needs_model
def test_app_sample_flow_shows_classification_and_remedy_sections():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    at.button[0].click().run()                               # "Sample cof_1" (coffee TRAIN leaf)
    assert not at.exception and "Accepted" in at.success[0].value
    heads = [h.value for h in at.subheader]
    assert "Coffee leaf stress classification (BRACOL)" in heads and "Remedy & management advisory" in heads
    assert at.metric[0].label.startswith("Estimated SPAD") and at.metric[1].label == "Predicted class"


# ---------------------------------------------------------------- frozen artefacts

def test_frozen_validation_code_unchanged():
    assert {p: sha(p) for p in FROZEN_VALIDATION_SHA256} == FROZEN_VALIDATION_SHA256


def test_remedy_module_unchanged():
    assert {p: sha(p) for p in FROZEN_REMEDY_SHA256} == FROZEN_REMEDY_SHA256


def test_frozen_spad_model_split_and_features_unchanged():
    rec = json.loads((PROJECT_ROOT / "reports/phase3_spad/test_metrics_svr_rbf.json").read_text())["sha256"]
    for f, k in (("models/tabular_svr_rbf.joblib", "tabular_svr_rbf.joblib"), ("models/spad_candidate.json", "spad_candidate.json"),
                 ("data/processed/coffee_splits.csv", "coffee_splits.csv"),
                 ("data/processed/coffee_features.csv", "coffee_features.csv")):
        assert sha(f) == rec[k], f
