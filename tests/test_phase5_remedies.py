"""Grounded remedy lookup (src/leaf_health/remedies): deterministic, citation-backed, anti-fabrication.

No models, no datasets, no network. Also re-checks that the frozen Phase 1-5 artefacts and code are
byte-identical and that nothing here unlocks the test split.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from leaf_health.remedies import lookup as L

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REMEDY_DIR = PROJECT_ROOT / "src/leaf_health/remedies"
REMEDY_PY = sorted(REMEDY_DIR.glob("*.py"))
DISEASES = ("rust", "leaf_miner", "phoma", "cercospora")
PHASE5_COMMIT = "9bc90c1"

# Pipeline + app sources as of the Phase 4B BRACOL integration (user-approved re-pin; they were frozen at
# 9bc90c1 until Phase 4B wired the BRACOL classifier and get_remedy() into them). Phase 1-4A sources are
# pinned by earlier test files.
FROZEN_PHASE5_SHA256 = {
    "src/leaf_health/pipeline/__init__.py": "9d5dd207048592641c6cf5f9aecca22c31d59cf506ecd5e9ce2763637eb30121",
    "src/leaf_health/pipeline/report.py": "a1528a0fe0b592aae1ca6a0ced87902182de1025a1532120cb71021bfcb2cd67",
    "src/leaf_health/pipeline/visuals.py": "6c61f5e93878aa51de86e045d20aeeda5639c3cea68a460e49cc9a261ea2e114",
    "app/streamlit_app.py": "994cf6d9c9d57a70cbf98322ac59254a3cc9e292d19d14f9bd18fe82b1393696",
}
FROZEN_VALIDATION_SHA256 = {
    "src/leaf_health/validation/__init__.py": "d7fda886890d163d525a73dfe71f5345546d488891ea58038201f8174d24c66c",
    "src/leaf_health/validation/gated_spad.py": "fd24951e0b2770adf618ef20ced8c57cd76f0a12e179e0d0b5a3123aa1896472",
    "src/leaf_health/validation/leaf_detector.py": "5c1b98db22d2783df5b0ebb28b103a45fd06020790bf9cf24dfb3e00a115aec4",
    "src/leaf_health/validation/leaf_validator.py": "7dd75a069678fa762d9f5e4b87d75bd35e5154b109943682992d90eaf69d886e",
}


def sha(p) -> str:
    return hashlib.sha256((PROJECT_ROOT / p).read_bytes()).hexdigest()


def _assert_no_remedy(r: dict, status: str):
    assert r["remedy_available"] is False
    assert r["remedy"] is None
    assert r["status"] == status
    assert r["status"] != L.STATUS_MATCHED
    assert "safety_disclaimer" in r and r["safety_disclaimer"]


# ---------------------------------------------------------------- matched lookups

@pytest.mark.parametrize("diagnosis, expected", [
    ("rust", "rust"), ("RUST", "rust"), ("  Rust \n", "rust"), ("coffee leaf rust", "rust"),
    ("Hemileia vastatrix", "rust"), ("Coffee-Leaf-Rust", "rust"),
    ("leaf_miner", "leaf_miner"), ("Leaf Miner", "leaf_miner"), ("leaf-miner", "leaf_miner"),
    ("miner", "leaf_miner"), ("Leucoptera coffeella", "leaf_miner"),
    ("phoma", "phoma"), ("PHOMA", "phoma"), ("Phoma leaf spot", "phoma"), ("Boeremia coffeae", "phoma"),
    ("cercospora", "cercospora"), ("Cercospora", "cercospora"), ("brown eye spot", "cercospora"),
    ("Cercospora coffeicola", "cercospora"),
])
def test_matched_lookup_and_alias_normalisation(diagnosis, expected):
    r = L.get_remedy(diagnosis)
    assert r["remedy_available"] is True
    assert r["status"] == L.STATUS_MATCHED == "MATCHED_VERIFIED_DISEASE"
    assert r["matched_disease"] == expected == r["remedy"]["disease_id"]
    assert r["input_diagnosis"] == diagnosis
    assert L.normalize_diagnosis(diagnosis) == expected


@pytest.mark.parametrize("disease", DISEASES)
def test_every_matched_remedy_is_complete_cited_and_disclaimed(disease):
    r = L.get_remedy(disease, confidence=0.99, min_confidence=0.5)
    assert r["remedy_available"] and r["confidence"] == 0.99
    rem = r["remedy"]
    for f in L.DISEASE_FIELDS:
        assert rem[f], f"{disease}: empty {f}"
    for f in ("cultural_and_sanitation_steps", "scouting_and_monitoring_notes", "general_management_classes"):
        assert isinstance(rem[f], list) and all(isinstance(x, str) and x.strip() for x in rem[f])
    assert r["source_references"] and r["source_references"] == rem["source_references"]
    for ref in r["source_references"]:
        assert ref["citation"].strip() and (ref["doi"] or ref["url"])
        if ref["doi"]:
            assert re.fullmatch(r"10\.\d{4,9}/\S+", ref["doi"]), ref["doi"]
        if ref["url"]:
            assert ref["url"].startswith("https://")
    d = r["safety_disclaimer"].lower()
    assert r["safety_disclaimer"] == rem["safety_disclaimer"]
    assert "extension" in d and "agronomist" in d and "label" in d and "regulation" in d


def test_management_classes_defer_specifics_to_local_rules():
    """No rates/doses are hard-coded; chemical classes defer to local extension rules and labels."""
    for disease in DISEASES:
        rem = L.get_remedy(disease)["remedy"]
        text = json.dumps(rem)
        assert not re.search(r"\d+(\.\d+)?\s*(ml|l|g|kg|%)\s*/\s*(ha|l|plant)", text, re.I), disease
        chem = [c for c in rem["general_management_classes"] if re.search(r"fungicide|insecticide", c, re.I)]
        assert chem and all("local" in c.lower() and "label" in c.lower() for c in chem), disease


def test_confidence_at_threshold_is_accepted():
    assert L.get_remedy("rust", confidence=0.5, min_confidence=0.5)["remedy_available"] is True


# ---------------------------------------------------------------- refusals (no remedy guessed)

@pytest.mark.parametrize("diagnosis", [None, "", "   ", "\t\n"])
def test_missing_diagnosis_returns_no_remedy(diagnosis):
    _assert_no_remedy(L.get_remedy(diagnosis), "NO_VERIFIED_DISEASE_DIAGNOSIS")


@pytest.mark.parametrize("diagnosis", ["healthy", "Healthy", " HEALTHY "])
def test_healthy_returns_no_remedy_but_routine_scouting(diagnosis):
    r = L.get_remedy(diagnosis)
    _assert_no_remedy(r, "HEALTHY_NO_REMEDY_NEEDED")
    assert "no disease treatment" in r["healthy_info"]["informational_note"].lower()
    assert r["healthy_info"]["routine_scouting_notes"]


@pytest.mark.parametrize("diagnosis", [
    "0", "1", 0, 1, 0.0, True, False,              # unverified coffee health_label_raw values
    "nitrogen_deficiency", "Nitrogen deficiency", "potassium deficiency", "chlorosis",
    "unhealthy", "diseased", "low spad", "SPAD 32.5", "32.5", 32.5,
    "rusty", "rust disease", "rust; phoma", "brown leaf spot", "leaf_rust_maybe",
    "tomato late blight", "powdery mildew", "Apple___Apple_scab", "unknown", "none", "null",
])
def test_unverified_or_unsupported_diagnosis_returns_no_remedy(diagnosis):
    r = L.get_remedy(diagnosis)
    expected = "NO_VERIFIED_DISEASE_DIAGNOSIS" if diagnosis is True or diagnosis is False else \
        "UNVERIFIED_OR_UNSUPPORTED_DIAGNOSIS"
    _assert_no_remedy(r, expected)
    assert r["matched_disease"] is None and r["source_references"] == []


@pytest.mark.parametrize("diagnosis", [*DISEASES, "healthy", "nonsense"])
def test_low_confidence_returns_no_remedy(diagnosis):
    _assert_no_remedy(L.get_remedy(diagnosis, confidence=0.49, min_confidence=0.5), "LOW_CONFIDENCE_DIAGNOSIS")


@pytest.mark.parametrize("bad", [-0.1, 1.01, float("nan"), "0.9", True])
def test_invalid_confidence_values_raise(bad):
    with pytest.raises(ValueError):
        L.get_remedy("rust", confidence=bad)
    with pytest.raises(ValueError):
        L.get_remedy("rust", min_confidence=bad)


def test_status_codes_are_the_documented_set():
    assert {L.STATUS_NO_DIAGNOSIS, L.STATUS_LOW_CONFIDENCE, L.STATUS_HEALTHY, L.STATUS_UNSUPPORTED,
            L.STATUS_MATCHED} == {"NO_VERIFIED_DISEASE_DIAGNOSIS", "LOW_CONFIDENCE_DIAGNOSIS",
                                  "HEALTHY_NO_REMEDY_NEEDED", "UNVERIFIED_OR_UNSUPPORTED_DIAGNOSIS",
                                  "MATCHED_VERIFIED_DISEASE"}


# ---------------------------------------------------------------- knowledge base integrity

def test_knowledge_base_structure_and_unique_aliases():
    kb = json.loads((REMEDY_DIR / "knowledge_base.json").read_text())
    assert set(kb["entries"]) == {*DISEASES, "healthy"}
    assert tuple(L.SUPPORTED_DISEASES) == DISEASES
    seen = {}
    for did, e in kb["entries"].items():
        assert e["disease_id"] == did
        for a in (did, *e["aliases"]):
            k = L._key(a)
            assert seen.setdefault(k, did) == did, f"alias {a!r} ambiguous"
    for k in ("0", "1", "nitrogen_deficiency", "unhealthy", "diseased"):
        assert k not in seen
    assert kb["citation_verification"]["limitation"]


def test_returned_payloads_are_copies_and_lookup_is_deterministic():
    a = L.get_remedy("rust")
    a["remedy"]["cultural_and_sanitation_steps"].clear()
    a["source_references"].clear()
    b, c = L.get_remedy("rust"), L.get_remedy("rust")
    assert b == c and b["remedy"]["cultural_and_sanitation_steps"] and b["source_references"]
    kb = L.load_knowledge_base()
    kb["entries"].clear()
    assert L.load_knowledge_base()["entries"]


# ---------------------------------------------------------------- isolation & anti-fabrication by construction

ALLOWED_IMPORTS = {"__future__", "argparse", "copy", "json", "math", "re", "functools", "pathlib",
                   "leaf_health.remedies", "leaf_health.remedies.lookup"}


def test_remedy_code_imports_only_stdlib_no_generators_models_or_data():
    for f in REMEDY_PY:
        tree = ast.parse(f.read_text())
        mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
               {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert mods <= ALLOWED_IMPORTS, (f.name, mods - ALLOWED_IMPORTS)
        consts = " ".join(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                          and not (n.value.startswith(("\"\"\"",)) or "\n" in n.value))
        for bad in ("coffee_splits", "coffee_features", "data/processed", ".joblib", "openai", "anthropic"):
            assert bad not in consts, (f.name, bad)


def test_import_and_lookup_do_not_load_models_or_touch_data():
    code = ("import sys; sys.path.insert(0, 'src'); import leaf_health.remedies as R; "
            "r = R.get_remedy('rust'); "
            "heavy = [m for m in ('torch', 'transformers', 'sklearn', 'cv2', 'numpy', 'pandas', 'streamlit', "
            "'leaf_health.models', 'leaf_health.data', 'leaf_health.pipeline', 'leaf_health.validation') "
            "if m in sys.modules]; print(r['remedy_available'], heavy)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=PROJECT_ROOT,
                         env={"PATH": "/usr/bin:/bin"}, timeout=60)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "True []"


def test_cli_entry_point():
    def run(*args):
        return subprocess.run([sys.executable, "-W", "error", "-m", "leaf_health.remedies.lookup", *args],
                              capture_output=True, text=True, cwd=PROJECT_ROOT,
                              env={"PATH": "/usr/bin:/bin", "PYTHONPATH": "src"}, timeout=60)
    ok = run("--diagnosis", "rust")
    assert ok.returncode == 0, ok.stderr
    r = json.loads(ok.stdout)
    assert r["remedy_available"] and r["matched_disease"] == "rust" and r["source_references"]
    for args, status in ((("--diagnosis", "1"), "UNVERIFIED_OR_UNSUPPORTED_DIAGNOSIS"),
                         ((), "NO_VERIFIED_DISEASE_DIAGNOSIS"),
                         (("--diagnosis", "Healthy"), "HEALTHY_NO_REMEDY_NEEDED"),
                         (("--diagnosis", "rust", "--confidence", "0.2", "--min-confidence", "0.6"),
                          "LOW_CONFIDENCE_DIAGNOSIS")):
        res = run(*args)
        assert res.returncode == 0, res.stderr
        j = json.loads(res.stdout)
        assert j["status"] == status and j["remedy"] is None and j["remedy_available"] is False
    assert run("--diagnosis", "rust", "--confidence", "1.5").returncode == 2


def test_remedies_wired_only_via_verified_bracol_diagnosis():
    """Phase 4B (user-approved): remedies are reachable only through the report's remedy_advisory(), which
    feeds get_remedy() solely with BRACOL-classifier-detected stress keys (or None). Not from SPAD, not from
    the app directly, and still NOT_ENABLED when the classifier is not enabled."""
    for p in ("src/leaf_health/pipeline/visuals.py", "app/streamlit_app.py"):
        assert "leaf_health.remedies" not in (PROJECT_ROOT / p).read_text(), p
    src = (PROJECT_ROOT / "src/leaf_health/pipeline/report.py").read_text()
    calls = re.findall(r"get_remedy\(([^,)]+)", src)          # real calls (skips the "get_remedy()" docstring mention)
    assert sorted(calls) == ['None', 'd["remedy_key"]'], calls
    from leaf_health.pipeline.report import UNENABLED_MODULES
    from leaf_health.pipeline import NOT_ENABLED
    assert UNENABLED_MODULES["remedy_recommendation"]["status"] == NOT_ENABLED


def test_remedy_code_never_unlocks_test():
    for f in REMEDY_PY:
        tree = ast.parse(f.read_text())
        assert not [k for n in ast.walk(tree) if isinstance(n, ast.Call) for k in n.keywords if k.arg == "allow_test"], f.name
        assert "allow_test" not in f.read_text(), f.name


# ---------------------------------------------------------------- frozen Phase 1-5 artefacts unchanged

def test_frozen_phase5_pipeline_and_app_unchanged():
    assert {p: sha(p) for p in FROZEN_PHASE5_SHA256} == FROZEN_PHASE5_SHA256


def test_frozen_phase4a_validation_code_unchanged():
    assert {p: sha(p) for p in FROZEN_VALIDATION_SHA256} == FROZEN_VALIDATION_SHA256


def test_frozen_model_split_and_features_unchanged():
    rec = json.loads((PROJECT_ROOT / "reports/phase3_spad/test_metrics_svr_rbf.json").read_text())["sha256"]
    assert sha("models/tabular_svr_rbf.joblib") == rec["tabular_svr_rbf.joblib"]
    assert sha("models/spad_candidate.json") == rec["spad_candidate.json"]
    assert sha("data/processed/coffee_splits.csv") == rec["coffee_splits.csv"]
    assert sha("data/processed/coffee_features.csv") == rec["coffee_features.csv"]


@pytest.mark.skipif(shutil.which("git") is None or not (PROJECT_ROOT / ".git").exists(), reason="git repo unavailable")
def test_existing_code_scripts_and_tests_identical_to_phase5_commit():
    # pipeline/ and the app are excluded since the user-approved Phase 4B integration (re-pinned above);
    # added files (new phases) are allowed, modifications/deletions of existing frozen files are not.
    frozen = ["src/leaf_health/models", "src/leaf_health/preprocessing", "src/leaf_health/validation",
              "scripts", "models/spad_candidate.json", "data/processed/coffee_splits.csv"]
    frozen += [str(p.relative_to(PROJECT_ROOT)) for p in (PROJECT_ROOT / "tests").glob("test_*.py")
               if p.name != Path(__file__).name]
    res = subprocess.run(["git", "diff", "--name-only", "--diff-filter=a", PHASE5_COMMIT, "--", *frozen],
                         capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=60)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "", f"frozen files changed since {PHASE5_COMMIT}: {res.stdout}"
