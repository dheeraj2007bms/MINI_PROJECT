# Leaf Health Analysis System: Full Project Handoff Report

**Prepared:** 2026-12-25 · **Project folder:** `leaf_health_system/` · **Git branch:** `phase3-spad`
**Purpose of this file:** a complete, self-contained briefing so that a new assistant (or person) can pick up the work without the earlier conversation history. Read section 0 first.

---

## 0. Read this first (instructions for the assistant taking over)

1. **What this is:** a Python 3.13 project that takes a smartphone photo of a **coffee leaf** and returns:
   - an estimate of its **SPAD value** (chlorophyll meter reading),
   - a **multi-label stress classification** (Rust, Phoma, Leaf Miner, Cercospora),
   - **grounded remedy guidance** from a hand-curated, cited knowledge base,
   - all wrapped in a JSON/Markdown report and a Streamlit web app usable from a phone.
2. **The project follows strict scientific guardrails.** Please keep them (section 7):
   - The two **test sets are locked** and have already been used once. Do not re-evaluate on them or tune against them.
   - Frozen models, splits and source files are **SHA-256 pinned by tests**. If you change a pinned file on purpose, update the pin in the same change and say so.
   - Never invent outputs. Unbuilt features are reported as `NOT_ENABLED_PENDING_VERIFIED_DATA`, never faked.
   - SPAD never drives a health verdict or a remedy. Remedies come only from the classifier's detected stresses.
   - "No annotated symptom" is **not** "healthy".
3. **Work style used so far:** each phase ends with a `PHASE*_REPORT.md`, all tests passing, and a stop for the owner's review before the next phase. Changes are not committed without the owner's approval.
4. **Detailed per-phase reports** are in the project root (`PHASE1_REPORT.md` … `PHASE5_REPORT.md`, `PHASE4B_BRACOL_INTEGRATION_REPORT.md`, `REMEDY_MODULE_REPORT.md`, `MOBILE_UI_REPORT.md`). A plain-language summary for non-experts is `PROJECT_WRITEUP.md`. This handoff summarises all of them.
5. **The zip does not contain the raw image datasets or the virtual environment** (too large). See section 11 for what is and isn't included.

---

## 1. Problem and objectives

Farmers need a cheap way to check coffee-plant health. A SPAD meter costs money, and expert visual diagnosis is slow and subjective. The goal is to work from **one smartphone photo**.

| # | Objective | Status |
|---|---|---|
| 1 | Estimate SPAD from a leaf photo | ✅ Done, locked test MAE 4.56, R² 0.885 |
| 2 | Classify coffee-leaf stresses (Rust, Phoma, Miner, Cercospora) | ✅ Done, locked test macro-F1 0.720 |
| 3 | Reject bad inputs (no leaf, fake leaf, drawings) before predicting | ✅ Built; real-leaf acceptance 98.4%. Rejection of real plastic leaves **not yet measured** |
| 4 | Remedy guidance from a cited knowledge base, never generated | ✅ Done and wired in |
| 5 | Simple web app, usable on a phone over local Wi-Fi | ✅ Done; mobile layout awaiting a test-pin decision (section 9) |
| 6 | Rigorous ML practice: leak-free, hash-locked splits; test used once; reproducible | ✅ Enforced by tests |

---

## 2. Environment

| Item | Value |
|---|---|
| Machine | MacBook, Apple Silicon (arm64), 8 GB RAM, macOS |
| Python | 3.13.18 (Homebrew `python@3.13`) in `.venv/` (the system default Python 3.15 is untouched) |
| Compute | CPU for inference (deterministic). MPS (Apple GPU) was used for CNN training only, which is not bit-reproducible |
| Key packages | torch 2.15, torchvision 0.29, opencv-python-headless 5.1, numpy 2.5, pandas 3.1, scikit-learn 1.9, scikit-image 0.26, transformers 5.24, streamlit 1.67, segno 1.6.6, pytest 9.2 |
| Exact versions | `requirements-lock.txt` (lower-bound pins in `requirements.txt`) |
| Pretrained weights | Downloaded once to `~/.cache/huggingface` (Grounding DINO tiny 689 MB, SigLIP base 813 MB) and `~/.cache/torch` (ResNet18, EfficientNet-B0). Never stored in the repo |
| Offline | After the first download, run with `HF_HUB_OFFLINE=1` |
| Config | `configs/paths.toml`, read with the stdlib `tomllib` via `src/leaf_health/config.py`. Relative paths resolve from the project root. Paths with spaces are preserved; override any dataset root with `LEAF_DATASET_<NAME>_ROOT` |

**Setup on a new machine:**
```bash
cd leaf_health_system
python3.13 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt      # or requirements.txt
# put the datasets back where configs/paths.toml expects them (section 3), or override with env vars
HF_HUB_OFFLINE=0 .venv/bin/python -m pytest          # first run downloads HF weights
```
The package is not pip-installed. Use `PYTHONPATH=src` for module CLIs. pytest sets this itself through `pyproject.toml`.

---

## 3. Datasets

| Dataset | Where it's expected | Content | Used for | Licence |
|---|---|---|---|---|
| **Coffee SPAD** | `src/leaf_health/DATA copy/` (`Images/cof_1.jpg … cof_425.jpg`, `coffee.xlsx`). Original at `~/Desktop/Mini project /DATA` (note the trailing space in "Mini project ") | 425 photos of single **detached** Arabica coffee leaves on light grey/white paper, all from one **realme 9** phone, 4000×3000, captured 2–5 Jan 2026 over 4 sessions. `coffee.xlsx` has `id, SPAD_1..SPAD_5, SPAD_Avg, Healthy/Unhealthy` | SPAD regression | PENDING_VERIFICATION |
| **BRACOL** (Arabica leaf stresses) | `data/raw/bracol/archive (2)/BRACOL_REVIEWED_ANNOTATIONS/BRACOL_REVIEWED` | 1,744 images, 2048×1024, Roboflow YOLOv8 **detection** export with classes Cercospora, Miner, Phoma, Rust. 272 images have empty label files | Stress classifier | Export states CC BY 4.0; not independently verified |
| BRACOL "original" export | same archive | 1,141 images, a pixel-identical **subset** of REVIEWED, but labels disagree on 411 | **Not used** (mixing would leak) | — |
| Maize spectral + SPAD | `~/Downloads/MLSdataset …` | Spectrometer reflectance, not images | Reference only. **Must never be used for image models** | PENDING |
| Winter wheat images | `~/Downloads/Winter Wheat Leaf Images Dataset` | Images with no labels | Not usable | PENDING |

Full inventory: `data/DATASET_INVENTORY.md`.

**Coffee data facts from the Phase 2 audit:**
- SPAD (mean of 5 readings) ranges 6.26–69.92, median 50.2, mean 43.8, sd 17.5. The distribution is left-skewed, with most leaves at 50–65 and a tail down to 6.
- Within-leaf reading spread is large for some leaves: std up to 18.15. 50 leaves are flagged as noisy, **kept, not altered**.
- 0 exact duplicates. One near-duplicate pair (cof_271 / cof_291, possibly the same leaf) is grouped together in train.
- The `Healthy/Unhealthy` 0/1 column's **meaning is UNVERIFIED** and is never used anywhere. Code 0 leaves average SPAD 26, code 1 average 56, but no mapping is assumed.

---

## 4. Architecture

```
photo ─► [1] Grounding DINO: find leaf ("a plant leaf.", box thr 0.35)
            │ no box → REJECT (detection)
            ▼
         [2] SigLIP real-vs-fake gate on the padded crop
            │ drawing / non-leaf / fake → REJECT (validation)
            ▼ accepted
   ┌────────┴──────────────────────────┐
   ▼ SPAD lane                          ▼ Stress lane
 [3] segmentation (LAB chroma + Otsu    [5] EfficientNet-B0 multi-label
     + darkness cue, 1024 px)               (Rust / Phoma / Miner / Cercospora,
 [4] 103 colour + GLCM texture features      per-label thresholds)
     → StandardScaler → RBF-SVR → SPAD      │ detected stresses only
     (+ QC flags, extremity advisories)     ▼
                                        [6] remedy lookup (curated KB, cited)
   └────────┬──────────────────────────┘
            ▼
       [7] analyze_leaf() report (JSON / Markdown) → CLI · Streamlit app · phone via QR
```
SPAD never feeds the stress or remedy lane. There is a diagram in `writeup_site/architecture.png` / `.svg`.

---

## 5. What was built, phase by phase

### Phase 1: environment and loaders (38 tests)
- Set up the venv, requirements, project skeleton and `config.py`, which handles the trailing-space path.
- `src/leaf_health/data/coffee.py` loads the 425 records with strict checks: duplicate IDs, missing or non-numeric SPAD, `SPAD_Avg` must equal the mean of the 5 readings within ±0.05, and images and records must match 1:1.

### Phase 2: audit, splits, segmentation, features (94 tests)
- **Audit** (`reports/phase2_audit/`): image integrity, EXIF, capture times, SPAD distribution.
- **Near-duplicates:** whole-image pHash was **rejected** because every photo looks alike (a leaf on paper). The method used is leaf-only SIFT + RANSAC with one-to-one matches and a scale constraint, at ≥25 inliers. It flagged 1 pair.
- **Split** (`data/processed/coffee_splits.csv` + `.meta.json`):
  - grouped by duplicate group and stratified over 10 SPAD bins, seed 20261124;
  - train **298** / val **64** / test **63**;
  - SHA-256 locked. `get_split_ids("test")` raises `TestSetLockedError` unless `allow_test=True`;
  - byte-identical when regenerated.
- **Segmentation** (`preprocessing/segmentation.py`):
  1. LAB chroma, blur, Otsu threshold (floor 12), plus a **darkness cue L < 90** so necrotic brown margins are kept.
  2. Open 5 px, close 15 px, keep the largest component, fill holes.
  3. Raise QC flags.
  - On all 425 images there were 0 failures and 1 flag, which was visually fine. Working resolution is a 1024 px longest side, with EXIF orientation applied.
- **Features** (`features/`): **103 features** on the leaf mask eroded by 3 px.
  - **Colour (67):** RGB, HSV-S/V and LAB, each with mean, std, median, p10, p25, p75, p90 and IQR, plus circular hue.
  - **GLCM texture (36):** 32 grey levels, distances 1/2/4, 4 angles; six properties, each summarised as mean and range over angles.
  - No vegetation-index or greenness proxies. Saved as `data/processed/coffee_features.csv`.

### Phase 3A: SPAD model development on train/val only (111 tests)
- All tuning used 5-fold GroupKFold on train; val was used for comparison only.

| Model | CV MAE | Val MAE | Val R² |
|---|---|---|---|
| Dummy (mean) | 15.34 | 15.46 | 0.00 |
| Ridge | 4.20 | 4.38 | 0.884 |
| ElasticNet | 4.20 | 4.41 | 0.884 |
| **SVR (RBF), C=100, ε=2.0, γ=0.001** | 4.10 ± 0.41 | **4.17** | **0.894** |
| Random Forest | 4.05 | 4.52 | 0.886 |
| Extra Trees | 4.01 | 4.46 | 0.885 |
| HistGradientBoosting | 4.16 | 4.69 | 0.872 |
| ResNet18 CNN (ImageNet, epoch chosen by CV) | 4.32 | 5.28 (bias +3.5) | 0.857 |
| Stack SVR + CNN | — | 4.06 (not significantly better) | 0.902 |

- **Frozen choice: `svr_rbf`.** Artefact `models/tabular_svr_rbf.joblib` (166 KB); metadata in `models/spad_candidate.json`.
- **Ablations:** inverse-variance weighting and a median-of-5 target did not help, so the target stays the plain mean of the 5 readings (`spad_mean_computed`).
- **Interpretability:** colour drives the prediction. Permuting all colour features raises MAE by 15.5 (back to no skill), while texture adds about 0.6.

### Phase 3B: one-time locked test (117 tests)
- **SPAD test results (n=63):**

  | Metric | Value |
  |---|---|
  | MAE | **4.56** (95% CI 3.65–5.55) |
  | RMSE | 5.97 |
  | R² | **0.885** |
  | Bias | +0.43 |
  | Max error | 16.8 |

- **Consistency:** test results match CV and val, with no overfitting.
- **Path parity:** the end-to-end `predict_spad()` matches the feature-table predictions to within 5e-4.
- **Regression to the mean:**
  - true SPAD > 60: under-predicted by about 3.7;
  - true SPAD < 20: over-predicted by about 5.0.
- **No extrapolation** outside the training range 8.6–69.9.
- **Worst errors:** cof_172, cof_198 and cof_261 (val) look green but have low recorded SPAD, a likely label issue. They were **not altered**.
- **Test unlock:** the only code that unlocks the coffee test set is `scripts/phase3b_test_eval.py`. It refuses to run again.

### Phase 4A: input gate (145 tests)
- **`validation/leaf_detector.py`:** Grounding DINO tiny. On val it detected 64/64 leaves, with box IoU 0.985 against the mask bounding box. It **does not reject non-leaves by itself**; it found a "leaf" in blank paper and in noise.
- **`validation/leaf_validator.py`:** SigLIP base with 4 prompts (real / fake / drawing / non-leaf).
  - Plain argmax called real coffee leaves "fake" (only 8% accepted), so a **two-stage rule** replaces it:
    1. `logsumexp(real, fake)` must beat the drawing and non-leaf logits.
    2. The margin `logit_real − logit_fake` must be ≥ **−4.3966**, the 1st percentile of the 298 train leaves.
  - Val acceptance is 63/64 (98.4%); cof_184 is falsely rejected. All 4 synthetic negatives were rejected.
- **`validation/gated_spad.py`:** runs detect → validate → the unchanged `predict_spad`. SPAD through the gate is bit-identical to calling `predict_spad` directly.
- **Not yet measured:** rejection of plastic, silk or printed leaves, and detection in cluttered or field scenes. These are marked `UNVERIFIED_PENDING_CUSTOM_SAMPLES`. Benchmark command:
  ```bash
  HF_HUB_OFFLINE=1 .venv/bin/python scripts/phase4a_eval_gate.py --skip-val \
      --fake-dir <dir> --non-leaf-dir <dir> --cluttered-dir <dir> --real-dir <dir>
  ```

### Phase 5: pipeline, report, Streamlit UI (174 tests)
- **`pipeline/report.py`:** `analyze_leaf(image_path, use_detector_crop=False, device="cpu", use_health=True)` and `analyze_leaf_with_visuals(...)`. The report is built by the pure function `build_report()`; `report_to_json` and `report_to_markdown` export it.
- **Report fields:**
  - `accepted`, `rejection_stage` (detection / validation / spad_qc), `detection`, `validation`;
  - `spad_estimation` (SPAD, expected error, locked-test benchmark, QC, advisories);
  - `health_classification`, `remedy_advisory`, `segmentation`, `unenabled_modules`, `pipeline_coverage`, `scientific_caveats`.
- **SPAD advisories:** predicted < 20 means the true value may be lower; predicted > 58 means it may be higher; plus out-of-range QC and crop-mode out-of-domain warnings.
- **`pipeline/visuals.py`:** the input image with the detector box, and the mask overlay.
- **`app/streamlit_app.py`:** upload, take photo or sample (cof_1/cof_2, train only). It shows the gate banner, the SPAD card, the stress card, the remedy tabs, visuals, technical expanders, and JSON/MD downloads. Models are cached with `@st.cache_resource`, and uploads go to a temp directory that is always deleted.

### Remedy module (`src/leaf_health/remedies/`)
- **Files:** `knowledge_base.json` (schema 1.0, `kb_version` 2026-11-25) and `lookup.py`. It is stdlib only: no LLM and no ML imports.
- **API:** `get_remedy(diagnosis, confidence=None, min_confidence=0.0)`. The first rule that applies wins:

  | Input | Status | Remedy |
  |---|---|---|
  | None or empty | `NO_VERIFIED_DISEASE_DIAGNOSIS` | — |
  | confidence < min | `LOW_CONFIDENCE_DIAGNOSIS` | — |
  | healthy | `HEALTHY_NO_REMEDY_NEEDED` | scouting note only |
  | anything unknown (`0`, `1`, nutrient terms, SPAD numbers, free text) | `UNVERIFIED_OR_UNSUPPORTED_DIAGNOSIS` | — |
  | `rust`, `leaf_miner`, `phoma`, `cercospora` (exact aliases only) | `MATCHED_VERIFIED_DISEASE` | full KB entry |

- **Entry contents:** cultural and sanitation steps, scouting notes, general management classes, cited references (DOI or URL) and a safety disclaimer.
- **No doses or rates:** a regex test enforces this, and chemical classes defer to local registration and labels.
- **References:**
  - **Rust:** Talhinhas 2017 (doi 10.1111/mpp.12512), Avelino 2015 (10.1007/s12571-015-0446-9), Pacific Pests fact sheet 141, Hawaii Department of Agriculture NPA 20-03.
  - **Leaf miner:** Dantas 2021 (10.3390/insects12121130), Esgario 2020 (10.1016/j.compag.2019.105162).
  - **Phoma:** Silva 2025 (Acta Sci. Agron. 47 e71454), EPPO *Boeremia coffeae*.
  - **Cercospora:** Pacific Pests fact sheet 142, Souza 2015 (10.1111/ppa.12250), Vale 2021 (10.1007/s10658-020-02170-y).
- **Limitation:** citations were checked to exist, but the full texts were not reviewed line by line. **An agronomist must review the KB before any farmer uses it.**
- **CLI:** `PYTHONPATH=src .venv/bin/python -m leaf_health.remedies.lookup --diagnosis rust --confidence 0.9 --min-confidence 0.5`

### Phase 4B: BRACOL stress classifier and remedy integration (286 tests)
- **Audit and split** (`scripts/phase4b_01_bracol_audit_split.py`):
  - REVIEWED export only. Image labels are derived from box presence and are multi-label; 333 images carry 2–4 stresses.
  - Class counts: Phoma 803 · Rust 687 · Miner 212 · Cercospora 129 · no annotated symptom 272.
  - Grouped split, stratified by label combination, seed 20261125: train **1221** / val **262** / test **261**. Hash-locked; `get_bracol_split("test")` is locked.
- **Model** (`src/leaf_health/health/`, `scripts/phase4b_02_train_bracol.py`):
  - EfficientNet-B0 (ImageNet) with a 4-way sigmoid head, trained with BCEWithLogits and `pos_weight = sqrt(neg/pos)`.
  - AdamW lr 3e-4, cosine schedule, 20 epochs, batch 8 (8 GB RAM limit), MPS.
  - Input: padded to 2:1, network sees 256×512.
  - Augmentation is geometry only, with **no colour jitter**.
  - Best epoch 14, chosen by val macro-F1.
  - Per-label thresholds tuned on val: Cercospora 0.45, Miner 0.90, Phoma 0.50, Rust 0.65.
  - Checkpoint `models/bracol_health_best.pt` (16 MB); metadata in `models/bracol_health_candidate.json`.
- **Locked test, run once (n=261):**

  | Metric | Value |
  |---|---|
  | Macro-F1 | **0.720** [0.651–0.778] |
  | Weighted-F1 | 0.830 |
  | Macro AUROC | **0.935** |
  | Best dummy baseline macro-F1 | 0.297 |

  | Class | F1 | AUROC |
  |---|---|---|
  | Rust | 0.940 | 0.988 |
  | Phoma | 0.833 | 0.929 |
  | Miner | 0.717 | 0.957 |
  | **Cercospora** | **0.389** | 0.867 |
  | no annotated symptom (derived) | 0.965 | — |

- **`health/predict.py::predict_health(image)`:** returns `predicted_class`, `remedy_key`, `confidence`, `probabilities`, `detected_stresses`, `thresholds` and caveats.
- **Wiring:** the classifier runs only on **accepted** images. Each detected stress triggers one `get_remedy(remedy_key, confidence, min_confidence=threshold)` call. When nothing is detected, a single `get_remedy(None)` call is made. Tests check that these are the only two call sites.
- **Unlock and re-run guards:** `scripts/phase4b_03_bracol_test_eval.py` is the only BRACOL test unlock, and it refuses to run again. Training also refuses to re-run once the test has been done.

### Mobile UI
- **`scripts/run_mobile_ui.py`:** launches Streamlit on `0.0.0.0:8501` in offline mode and prints the LAN URL plus a QR code (terminal and PNG). Options: `--port`, `--host`, `--ip`, `--online`, `--ssl-cert/--ssl-key`, `--no-qr`, `--dry-run`.
- **`pipeline/lan_qr.py`:** LAN IP detection, URL building and QR rendering.
- **App layout:** responsive, with the input card on the main page (Upload / Take photo / Samples) and CSS for 375–430 px screens.
- **Live camera on the phone:** `st.camera_input` needs HTTPS (or localhost). Over plain http on the LAN, "Upload photo" opens the phone camera instead. The HTTPS path is documented but **untested on a real phone**.

---

## 6. Code map

```
leaf_health_system/
├── app/streamlit_app.py              web UI (renders only under __main__)
├── configs/paths.toml                dataset paths and status flags
├── data/
│   ├── DATASET_INVENTORY.md
│   ├── raw/bracol/                   (not in zip) BRACOL images
│   ├── interim/                      regenerable caches (masks, CNN crops)
│   └── processed/                    coffee_splits.csv/.meta.json, coffee_features.csv/.meta.json,
│                                     bracol_splits.csv/.meta.json   ← LOCKED, hash-pinned
├── models/                           *.json metadata (tracked) + *.joblib/*.pt binaries (git-ignored)
├── reports/phase2_audit | phase3_spad | phase4_validation | phase4b_health
├── scripts/                          numbered per phase; run in order (see each phase report)
│   ├── phase2_01..05_*.py            audit, seg QC, near-dups, splits, features
│   ├── phase3_01..04_*.py            tabular, cnn, analysis, package
│   ├── phase3b_test_eval.py          ONE-TIME coffee test unlock (already run)
│   ├── phase4a_calibrate_validator.py, phase4a_eval_gate.py
│   ├── phase4b_01..03_*.py           BRACOL audit/split, train, ONE-TIME test eval (already run)
│   └── run_mobile_ui.py
├── src/leaf_health/
│   ├── config.py
│   ├── data/          coffee.py, bracol.py, splits.py, near_duplicates.py, hashing.py
│   ├── preprocessing/ io.py (load_working_rgb), segmentation.py (segment_leaf)
│   ├── features/      color.py, texture.py, pipeline.py
│   ├── models/        data.py, metrics.py, tabular.py, cnn.py, predict.py (predict_spad)
│   ├── validation/    leaf_detector.py, leaf_validator.py, gated_spad.py
│   ├── health/        dataset.py, train.py, predict.py (predict_health)
│   ├── remedies/      knowledge_base.json, lookup.py (get_remedy)
│   ├── pipeline/      report.py (analyze_leaf), visuals.py, lan_qr.py
│   └── DATA copy/     (not in zip) coffee images + coffee.xlsx
├── tests/                            ~300 pytest tests (section 8)
├── writeup_site/                     index.html + architecture diagram
└── PHASE*_REPORT.md, REMEDY_MODULE_REPORT.md, MOBILE_UI_REPORT.md, PROJECT_WRITEUP.md, HANDOFF_REPORT.md
```

**Key commands**
```bash
# Full analysis of one image (JSON to stdout; optional files)
HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m leaf_health.pipeline.report <image> \
    [--crop] [--device mps] [--no-health] [--out-md r.md] [--out-json r.json]

# Individual stages
PYTHONPATH=src .venv/bin/python -m leaf_health.models.predict <image>              # SPAD only
PYTHONPATH=src .venv/bin/python -m leaf_health.validation.gated_spad <image>       # gate + SPAD
PYTHONPATH=src .venv/bin/python -m leaf_health.remedies.lookup --diagnosis rust

# Web app
HF_HUB_OFFLINE=1 .venv/bin/streamlit run app/streamlit_app.py        # desktop, localhost:8501
.venv/bin/python scripts/run_mobile_ui.py                             # phone over Wi-Fi, prints QR

# Tests
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest          # all
.venv/bin/python -m pytest -m "not dataset"          # without the image datasets
```

---

## 7. Guardrails and conventions (please keep them)

1. **Locked test sets.**
   - Coffee: only `scripts/phase3b_test_eval.py` may pass `allow_test=True`.
   - BRACOL: only `scripts/phase4b_03_bracol_test_eval.py` may pass `allow_bracol_test=True`.
   - AST tests enforce both. Both scripts have already run and refuse to run again.
   - New work must use train for fitting and val for selection. A new "final" test number requires **new, never-seen data**.
2. **Fit on train only.** Scalers, hyperparameters, thresholds and calibration are fit on train, or train-CV/val for selection. Metadata JSONs record SHA-256 of the train IDs and the split manifest.
3. **Hash pins.** Tests pin SHA-256 of:
   - the frozen model files, `spad_candidate.json`, the split CSVs and `coffee_features.csv`;
   - the `src/leaf_health/{models,preprocessing,validation}` source, the remedy module, and the pipeline and app files.

   Intentional changes must re-pin with a stated reason; this is how Phase 4B handled it.
4. **No fabrication.**
   - Species ID, nutrient deficiency and environmental sensors stay `NOT_ENABLED_PENDING_VERIFIED_DATA`.
   - The coffee 0/1 health column is never used.
   - "No annotated symptom" is never called healthy.
   - SPAD is never turned into a deficiency or health verdict.
5. **Remedies only from the KB,** only for classifier-detected stresses above their per-label threshold, and always with the safety disclaimer. No doses.
6. **Geometry-only augmentation** for image models, because colour carries the signal.
7. **Binaries out of git.** `.gitignore` excludes data, `*.joblib`, `*.pt`, `*.safetensors` and similar. Metadata JSON stays tracked.
8. **Reports:** each step ends with a Markdown report and a full test run.

---

## 8. Current state (verified 2026-12-25)

**Git** (branch `phase3-spad`; `main` also exists):
```
9bc90c1 Phase 5 complete: end-to-end report pipeline and Streamlit web UI (174 tests)
d14cf46 Phase 4A complete: Grounding DINO detector + SigLIP validator gate (145 tests)
312079a Phase 3B complete: locked test evaluation report (SVR MAE 4.56, R2 0.885)
2688cbc Phase 3B (WIP): one-time locked test evaluation of frozen svr_rbf
c7b3fc4 Phase 3A: SPAD regression on train/val only; freeze svr_rbf candidate
16a1ff1 Phase 1 & 2 baseline: environment, audit, splits, segmentation, features
```
**Uncommitted work:**
- **Modified:** `.gitignore`, `app/streamlit_app.py`, `configs/paths.toml`, `data/DATASET_INVENTORY.md`, `requirements*.txt`, `pipeline/__init__.py`, `pipeline/report.py`.
- **New:** the Phase 4B scripts, `bracol_splits.*`, `bracol_health_candidate.json`, `reports/phase4b_health/`, `run_mobile_ui.py`, `lan_qr.py`, the remedy module and its tests, and the reports (4B, remedy, mobile, writeup).

**Test suite now:** `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest` gives **299 passed, 1 failed**. The one failure is expected bookkeeping, not a bug:

| Failing test | Cause | Fix |
|---|---|---|
| `tests/test_phase5_remedies.py::test_frozen_phase5_pipeline_and_app_unchanged` | It pins `app/streamlit_app.py` to the pre-mobile hash `8b6f487e…`. The mobile UI changed the app, so it is now `994cf6d9…` | **Owner decision pending** (section 9, item 1) |

(`test_data_copy_exact_layout` failed earlier because `src/leaf_health/DATA copy/Images.zip` had been deleted. It was restored on 2026-12-25 from a byte-identical copy of the original, and the test passes.)

---

## 9. Open decisions and to-do list (in suggested order)

1. **Resolve the app hash-pin conflict.** Two options:
   - **A (recommended):** re-pin `app/streamlit_app.py` in `test_phase5_remedies.py` to the reviewed mobile version, and re-pin any test that pins that test file.
   - **B:** restore the old app and ship the mobile UI as a separate `app/mobile_app.py`.
2. **Commit the pending work** in logical commits (Phase 4B, remedy module, mobile UI, docs), then consider merging `phase3-spad` into `main`.
3. **Measure the gate on real spoofs:** photograph plastic, silk and printed leaves, non-leaf objects and leaves on the plant, then run `phase4a_eval_gate.py --skip-val ...`. If fakes pass, recalibrate the gate as two-class using a **separate held-out** set of fakes.
4. **Domain check of the stress classifier on the coffee SPAD photos.** There is no disease ground truth for them. cof_1 scored Rust 0.607 against a 0.65 threshold, so domain shift is a real risk. Labelling a sample of coffee photos would allow a proper check.
5. **Improve Cercospora** (F1 0.39) by collecting more examples, using focal loss or class-balanced sampling, or training at higher resolution. Evaluate on val only.
6. **Agronomist review of `knowledge_base.json`** before farmer-facing use.
7. **Provenance items still open:** dataset licences, the coffee dataset source paper, the SPAD meter model, the meaning of the coffee 0/1 column, and whether cof_271/cof_291 is the same leaf.
8. **Future features** (all need verified data first):
   - field and on-plant photos, other crops, a verified "healthy" class;
   - SPAD-to-nitrogen thresholds, IoT sensors;
   - an on-device model (TFLite or Core ML), multi-language UI.

---

## 10. Known limitations (state these honestly in any write-up)

- **SPAD domain:**
  - coffee only, one phone (realme 9), detached leaf on light paper, indoor light;
  - field photos are out of domain;
  - accuracy is about ±4.6 SPAD, with regression to the mean at the extremes;
  - no extrapolation below 8.6 or above 69.9.
- **Label noise:** within-leaf SPAD spread up to std 18. Some leaves look green but have low recorded SPAD (cof_172, cof_198, cof_261).
- **Gate:**
  - about 1–2% of real leaves are falsely rejected, more often dark glossy healthy ones;
  - rejection of real plastic leaves is unmeasured and probably weak;
  - the detector alone accepts almost anything.
- **Stress classifier:**
  - Cercospora is unreliable;
  - the near-perfect "no annotated symptom" score may be a shortcut;
  - labels come from detection boxes with unknown noise;
  - not validated on the coffee SPAD photos;
  - MPS training is not bit-reproducible (CPU inference is deterministic).
- **Remedies:** general integrated-management guidance, not prescriptions. They need agronomist review.

---

## 11. What's in the zip

The handoff zip is built to fit upload limits. It **includes**:
- all source code, scripts, tests, the app, configs and `writeup_site/`;
- all reports and Markdown docs, and the `.git` history (about 9 MB);
- the locked split files and `coffee_features.csv` (`data/processed/`);
- model metadata JSONs, the frozen SPAD model `models/tabular_svr_rbf.joblib` (166 KB) and the stress checkpoint `models/bracol_health_best.pt` (16 MB).

It **excludes**:
- `.venv/` (1.6 GB): recreate it from `requirements-lock.txt`;
- `src/leaf_health/DATA copy/` (742 MB of coffee images plus the 775 MB `Images.zip` duplicate) and `data/raw/bracol/` (349 MB);
- `data/interim/` (regenerable caches);
- the unused alternate models (ResNet18 `.pt` files, other `.joblib` files): regenerate them with the `phase3_*` scripts;
- Hugging Face and torch weights, which download on first run;
- `__pycache__`, `.pytest_cache` and `.DS_Store`.

Without the image datasets, the tests marked `dataset` and the integration tests will fail or skip. Code-only checks can run with `pytest -m "not dataset"`. The hash-pinned frozen files are included unchanged, so those pins still hold.
