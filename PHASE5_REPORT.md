# Phase 5: End-to-End Pipeline, Leaf Analysis Report and Local Web UI

**Date:** 2026-11-25 · **Scope:** integration only. No model was trained, refit or re-tuned, and no new prediction task was added.

## Summary

- **One call runs the whole verified chain.** `analyze_leaf()` takes a leaf photo through detection, real-leaf validation, segmentation visuals and SPAD estimation, and returns one JSON report. It can be exported as `.json` or `.md`.
- **Two front ends:** a CLI and a local Streamlit app.
- **Nothing is fabricated:**
  - Species, health, nutrient, remedy and sensor outputs are not produced. They appear only as `NOT_ENABLED_PENDING_VERIFIED_DATA` entries.
  - SPAD is never turned into a health or deficiency verdict.
- **Tests:** 174 pass, 0 fail. That is 145 existing tests, unmodified, plus 29 new ones.
- **Streamlit smoke check:** the app starts headless and was then shut down cleanly.

---

## 1. Frozen Phase 1–4A assets: 0 modifications

| Check | Result |
|---|---|
| `git diff HEAD` (Phase 4A commit `d14cf46`) over `src/leaf_health/models/`, `src/leaf_health/preprocessing/`, `src/leaf_health/validation/`, `scripts/` (incl. `phase3*` and `phase4a*`), `tests/`, `models/` and `coffee_splits.csv` | **empty**: no tracked file changed |
| SHA-256 of `tabular_svr_rbf.joblib`, `spad_candidate.json`, `coffee_splits.csv` and `coffee_features.csv` vs the Phase 3B record | unchanged (Phase 3B, 4A and new Phase 5 tests) |
| SHA-256 of `src/leaf_health/validation/*.py` | pinned in `tests/test_phase5_pipeline.py`; unchanged |
| SHA-256 of `src/leaf_health/models/*.py` and `preprocessing/*.py` | pinned in `tests/test_phase4a_gate.py`; unchanged |
| Test split | still locked. Phase 5 code contains no `allow_test` keyword (AST test). The app's sample buttons only offer IDs confirmed to be in the train split. |

Tracked files modified: `requirements.txt` and `requirements-lock.txt`.

New files:
- `src/leaf_health/pipeline/` (`__init__.py`, `report.py`, `visuals.py`)
- `app/streamlit_app.py`
- `tests/test_phase5_pipeline.py`
- `PHASE5_REPORT.md`

## 2. Installation

| Item | Value |
|---|---|
| Installed | **`streamlit` 1.67.0** |
| Pulled in (all new packages; a pip dry-run and a freeze diff confirmed no existing package changed version, e.g. protobuf stays 7.36.2) | `altair` 6.3.0, `pyarrow` 26.0.1, `pydeck` 0.9.3, `starlette` 1.10.0, `uvicorn` 0.54.0, `websockets` 17.4, `requests` 2.34.2, `jsonschema` 4.26.0, and others; full list in `requirements-lock.txt` |
| `.venv` size | 1.4 GB → 1.6 GB |
| Free disk | **25 GiB before → 24 GiB after** |
| Pretrained weights | unchanged: 1.4 GB in `~/.cache/huggingface`, outside the repo |

## 3. End-to-end pipeline: `src/leaf_health/pipeline/`

`analyze_leaf(image_path, use_detector_crop=False, device="cpu")` returns the report. `analyze_leaf_with_visuals(...)` returns `(report, visuals)`. Each stage delegates to frozen, verified code:

| Stage | Delegated to | Notes |
|---|---|---|
| 1. Detection | Phase 4A `detect_validate_and_predict_spad` → `detect_leaf` | Grounding DINO tiny; box threshold 0.35 |
| 2. Validation | same wrapper → `validate_leaf` on the padded crop | SigLIP; two-stage rule; fake-margin threshold −4.3966 |
| 3. Segmentation and visuals | `visuals.py` → Phase 2 `segment_leaf` and `overlay` (imported, not changed) | in-memory RGB arrays: input + detector box, mask overlay. The mask overlay is produced only for accepted inputs, and in crop mode is drawn on the crop. |
| 4. SPAD | same wrapper → untouched `predict_spad` | rejection at stage 1 or 2 means `spad_estimation: null` |
| 5. Report | `build_report()`, a pure function tested without models | schema below |

Report schema (`report_version` 5.0):

- **Top level:** `timestamp_utc`, `input_filename`, `accepted`, `rejection_stage`, `rejection_reason`.
- **`detection`:** `leaf_detected`, `num_detections`, `primary_box`, `primary_score`, `box_area_fraction`, `image_size`, `prompt`, `thresholds`, `model_id`.
- **`validation`:** `decision`, `is_valid_leaf`, the four `*_score` values, `real_vs_fake_margin`, `stage1_winner`, `all_prompt_scores`, `thresholds`, `model_id`. It is `null` if nothing was detected.
- **`spad_estimation`:** `spad`, `unit`, `model: "svr_rbf"`, `ok`, `expected_error`, `locked_test_benchmark {mae 4.56, rmse 5.97, r2 0.885, n 63, mae_ci95 [3.65, 5.55]}` (a test checks these against the Phase 3B JSON), `qc`, `out_of_domain_crop_warning`, `advisories`, `interpretation_note`.
  - **Extremity advisories:**
    - predicted SPAD < 20: the Phase 3B test bias for that band was +4.95, so the true value may be lower;
    - predicted SPAD > 58: the bias for measured > 60 was −3.72, so the true value may be higher.

    Both are described as regression toward the mean.
  - **Other advisories:** a QC advisory if the prediction or any feature is outside the training range, and an out-of-domain advisory in crop mode.
  - **SPAD QC failure:** if the frozen SPAD pipeline's own QC blocks the estimate after the gate passes (e.g. empty mask), the report shows `accepted: false, rejection_stage: "spad_qc"` with `spad: null`.
- **`unenabled_modules`:** `species_identification`, `health_classification`, `nutrient_deficiency`, `remedy_recommendation` and `environmental_sensors`, each with `status: "NOT_ENABLED_PENDING_VERIFIED_DATA"` and a one-line reason.
- **`pipeline_coverage`:** the status of each module with its evidence. Used by the UI table.
- **`scientific_caveats`:** the domain limits: coffee only; detached leaf on light paper; locked-test accuracy; regression toward the mean; SPAD is not a verdict; plastic-leaf and clutter rejection `UNVERIFIED_PENDING_CUSTOM_SAMPLES`; about 1–2% false rejects of real leaves.
- **`segmentation`:** `mask_coverage` and `flags` for accepted inputs; `null` otherwise.

Exports: `report_to_json(report)` (handles numpy types) and `report_to_markdown(report)`.

## 4. Local web UI: `app/streamlit_app.py`

**Sidebar:**
- uploader (jpg, jpeg, png, webp);
- "Sample cof_1" and "Sample cof_2" buttons (train leaves, checked against the split manifest when the app runs; never test);
- the toggle "Use detector crop for SPAD (cluttered background — experimental / out-of-domain)", default off;
- device selector (`cpu` by default; `mps` appears only if available);
- an offline-mode indicator.

**Main view:**
1. **Gate banner:** green "Accepted", or red "Rejected at stage … — reason".
2. **SPAD card:** the estimate, "Typical error ± 4.56 SPAD (locked test MAE, n=63, R² 0.885)", QC status, and any extremity, QC or out-of-domain warnings. It also states that no health or nutrient verdict is derived from SPAD.
3. **Visual row:** the input with the Grounding DINO box, next to the Phase 2 segmentation-mask overlay.
4. **Expanders:** detection JSON; SigLIP per-prompt table (softmax, sigmoid, logit), margin and thresholds; SPAD QC flags.
5. **Pipeline coverage table:** ✅ Active & verified / 🟡 Active, partially verified / ⛔ Not enabled (pending verified data). Followed by the scientific caveats.
6. **Download buttons:** `.json` and `.md`.

**Behaviour:**
- **Model loading:** `@st.cache_resource` warms Grounding DINO, SigLIP and the SPAD model once per device. Results are cached per (image hash, crop, device), so a download click does not re-run inference.
- **Uploads:** written to a `tempfile.TemporaryDirectory` that is always removed after inference. The report shows the original filename.
- **Import safety:** the UI renders only under `if __name__ == "__main__"`. Importing the file loads no models; a test checks this.
- **Offline:** with `HF_HUB_OFFLINE=1`, everything loads from the local cache. The smoke check below ran in that mode.

## 5. Commands

```bash
# CLI: JSON to stdout, optional Markdown/JSON files
HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m leaf_health.pipeline.report <image> \
    [--crop] [--device mps] [--out-md report.md] [--out-json report.json]

# Web UI (opens at http://localhost:8501)
HF_HUB_OFFLINE=1 .venv/bin/streamlit run app/streamlit_app.py

# Tests
.venv/bin/python -m pytest
```

Example CLI result, train leaf `cof_1`:
- `accepted: true`, SPAD **52.535**, which is identical to `predict_spad`;
- no advisories; mask coverage 0.394.

A synthetic blank-paper image gives `accepted: false`, `rejection_stage: "validation"`, "Classified as not a plant leaf.", and `spad_estimation: null`.

## 6. Verification

### Full test suite

`HF_HUB_OFFLINE=1 .venv/bin/python -m pytest` gives **174 passed, 0 failed** (26.6 s). That is the 145 Phase 1–4A tests, unmodified, plus 29 new tests in `tests/test_phase5_pipeline.py`:

| Group | Tests |
|---|---|
| Schema and export | Accepted-report schema; locked benchmark equals the Phase 3B JSON (rounded); JSON round-trip and Markdown sections for accepted and both rejection types; numpy-safe JSON |
| Rejection means no SPAD | Detection rejection; validation rejection (fake and non-leaf); SPAD-QC failure is not reported as accepted |
| Advisories | 7 boundary cases for < 20 and > 58 (20.0 and 58.0 give no advisory); QC and crop-mode advisories |
| No fabrication | All 5 unbuilt modules are `NOT_ENABLED_PENDING_VERIFIED_DATA` in every report type. A scan of the report output (excluding the fixed disclaimer, coverage and caveat sections) finds no healthy/unhealthy, deficient, disease, species, remedy, nitrogen or fertiliser terms. |
| Visuals | Box overlay leaves the input unmodified; mask overlay and PNG encoding; `analyze_leaf_with_visuals` with a mocked gate (rejected: no mask overlay; accepted: overlay present) |
| App and guards | `py_compile` plus an AST check for the `__main__` guard; app and pipeline import without loading `transformers`; AppTest initial render (no exceptions; crop toggle off; device cpu); no `allow_test` in Phase 5 code; frozen validation-code hashes; frozen model, split and feature hashes |
| Integration (real weights; train leaf cof_1) | `analyze_leaf` SPAD and QC are identical to `predict_spad`; both overlays are valid uint8 images; segmentation coverage matches SPAD QC. AppTest sample flow: click "Sample cof_1" → Accepted banner, SPAD metric shown, no exceptions. |

### Headless Streamlit smoke check

`HF_HUB_OFFLINE=1 streamlit run app/streamlit_app.py --server.headless true --server.port 8599`:

- `/_stcore/health` returned `ok` after about 1 s, and `/` returned HTTP 200;
- the server log had no errors;
- the process was killed, and `pgrep` confirmed no Streamlit process was left running.

The full UI flow (sample → analysis → banner, metric, tables) was also exercised in-process through Streamlit's `AppTest`.

## 7. Project status

### Verified and ready

| Component | Evidence |
|---|---|
| SPAD estimation from a phone photo (`svr_rbf`) | Locked test, used once: MAE 4.56 (95% CI 3.65–5.55), RMSE 5.97, R² 0.885, n = 63 coffee leaves |
| Leaf segmentation (Phase 2) | QC with visual review on all 425 images; 1 flagged and visually correct |
| Leaf detection (Grounding DINO) | Val: 64/64 detected, box IoU 0.985 (leaf on paper) |
| Real-leaf gate (SigLIP) | Val: 98.4% of real leaves accepted; 4/4 synthetic negatives rejected |
| Gated inference, report, CLI and web UI | SPAD through every path is identical to the Phase 3B-verified path; 174 tests pass |

### Active but not verified

| Item | Status |
|---|---|
| Rejecting physical plastic/silk leaves, printed or drawn leaves | `UNVERIFIED_PENDING_CUSTOM_SAMPLES`. Measure it with `scripts/phase4a_eval_gate.py --skip-val --fake-dir … --non-leaf-dir …` |
| Leaf detection in cluttered or outdoor scenes, and SPAD on detector crops | `UNVERIFIED_PENDING_CUSTOM_SAMPLES`; crop mode is flagged `out_of_domain_crop_warning` |
| Other species, cameras, backgrounds, lighting | Untested; the SPAD model is coffee-only and specific to this capture setup |

### Waiting for verified data (not enabled; no outputs produced)

| Module | Blocking requirement |
|---|---|
| Species identification | A verified multi-species leaf dataset |
| Health / disease classification | Verified health or disease labels. The coffee 0/1 column's meaning is still UNVERIFIED. |
| Nutrient deficiency | Verified nutrient labels, or validated SPAD-to-nutrient thresholds for this crop |
| Remedy recommendation | Verified diagnoses, plus a sourced agronomic knowledge base |
| Environmental sensors (temperature, humidity) | Planned future hardware; no sensor data yet |

### Open provenance items (carried over)

Dataset licence (PENDING_VERIFICATION), SPAD meter model, source paper, and the meaning of `health_label_raw`.

**Stopping here** for your review. Phase 5 changes are not committed (working tree on branch `phase3-spad`, on top of `d14cf46`).
