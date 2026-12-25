# Phase 4B — BRACOL Coffee-Leaf Stress Classifier + Grounded Remedy Integration

**Status:** complete, awaiting review. **Branch:** `phase3-spad`. **Base commit:** `9bc90c1`. **Nothing committed.**

**Tests:** `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest` reports **286 passed, 0 skipped, 0 failed** in 30 s.

## Decisions you made before work started

| Question | Decision |
|---|---|
| BRACOL comes as **detection boxes**, not image labels | **Multi-label** classifier: one sigmoid per stress. Image labels come from box presence. |
| 272 images have **empty** label files | Recorded as `no_annotated_symptom`, **never "healthy"**. No remedy is looked up for them. |
| Step 3 conflicts with 3 tests in `test_phase5_remedies.py` | **Update only those 3 tests.** See §5. |
| EfficientNet-B0 ImageNet weights (~20 MB) | Approved. They were already in `~/.cache/torch`, so nothing was downloaded. |

---

## 1. BRACOL audit and split

`scripts/phase4b_01_bracol_audit_split.py` writes `reports/phase4b_health/bracol_audit.json`, `bracol_split_summary.csv` and `bracol_near_duplicates.jpg`.

| Finding | Value |
|---|---|
| Layout | `data/raw/bracol/archive (2)/` holds 2 Roboflow YOLOv8 exports, each with `train/ valid/ test/` folders of `images/*.jpg` and `labels/*.txt`, plus a `data.yaml` |
| Exports | **REVIEWED:** `bracol-validado` v3, 1744 images. **ORIGINAL:** `bracol-original-detect` v1, 1141 images. Both state CC BY 4.0 (not independently verified). |
| Classes (`data.yaml`) | `['Cercospora', 'Miner', 'Phoma', 'Rust']`. There is **no healthy class.** |
| Label type | **Multi-label.** 333 of 1744 images carry 2–4 stresses. 272 have empty label files. |
| Readability | 1744/1744 decode with OpenCV, all 2048×1024. 0 malformed label lines. |
| Exact duplicates | 0 by SHA-256 |
| Near-duplicates | 1 pair, ids 758/759: the same leaf photographed twice (checked visually). Grouped together. |
| Overlap between exports | ORIGINAL is a subset of REVIEWED: the same 1141 photos, pixel-identical (dHash 0). **Labels disagree on 411 of them** and Roboflow splits on 176. **Only REVIEWED is used.** Mixing them would leak leaves across splits. |
| Images per class (REVIEWED) | Phoma 803 · Rust 687 · Miner 212 · Cercospora 129 · no annotated symptom 272 |

**How the split was built** (`data/processed/bracol_splits.csv` plus `.meta.json`):
- **Seed:** 20261125.
- **Unit:** the leaf group (exact duplicates plus near-duplicates), so 0 groups cross splits.
- **Stratification:** by label combination. Combinations with fewer than 8 images are pooled.
- **Roboflow's own splits:** ignored.
- **Lock:** SHA-256 `06987f17…`.

| Split | n | Cercospora | Miner | Phoma | Rust | no annotated symptom |
|---|---|---|---|---|---|---|
| train | 1221 | 7.5% | 12.1% | 46.0% | 39.6% | 15.6% |
| val | 262 | 7.6% | 12.6% | 45.8% | 39.3% | 15.6% |
| test | 261 | 6.9% | 11.9% | 46.4% | 38.7% | 15.7% |

- **BRACOL test lock:** `get_bracol_split("test")` raises `TestSetLockedError`. Exactly one call in the codebase passes `allow_bracol_test=True`: `scripts/phase4b_03_bracol_test_eval.py`. An AST test enforces this.
- **Coffee SPAD test lock:** untouched. No new code contains `allow_test`.
- **Config and docs:** `configs/paths.toml` has a new `[datasets.bracol]` (licence `PENDING_VERIFICATION`, `empty_label_meaning = "UNVERIFIED"`), and the dataset is documented in `data/DATASET_INVENTORY.md` §4.
- **Git:** `data/raw/*` was already git-ignored. `.gitignore` gained exceptions so the small split CSV and meta file are tracked.

## 2. Classifier (`src/leaf_health/health/`, `scripts/phase4b_02_train_bracol.py`)

**Model:** `torchvision.efficientnet_b0(weights="DEFAULT")` (IMAGENET1K_V1) with a new 4-way linear head, trained with `BCEWithLogits` and per-label `pos_weight = sqrt(neg/pos)`.

**Training setup:**
- **Optimizer:** AdamW, lr 3e-4, weight decay 1e-4, 1 warm-up epoch, then cosine decay over 20 epochs.
- **Batch size:** 8. The planned batch of 16 at 256×512 exhausted this Mac's 8 GB, so I measured and reduced it.
- **Device and seed:** MPS, seed 20261125.
- **Data:** TRAIN only.

**Preprocessing:**
- **Geometry only:** portrait images are rotated to landscape and padded to 2:1 with the median border colour, never stretched.
- **Sizes:** images are cached at 288×576; the network sees 256×512.

**Augmentation:** geometry only, so lesion colour cues are preserved:
- random resized crop (scale 0.8–1, aspect ratio 1.8–2.2);
- horizontal and vertical flips;
- rotation ±10°;
- **no colour jitter.**

**Selection:**
- **Checkpoint:** chosen by best **VAL macro-F1 at 0.5**, which was epoch 14 of 20.
- **Thresholds:** per-label, F1-optimal on VAL: Cercospora 0.45, Miner 0.90, Phoma 0.50, Rust 0.65.

**Artifacts:**
- `models/bracol_health_best.pt`: 16 MB, git-ignored.
- `models/bracol_health_candidate.json`: tracked. Records classes, thresholds, checkpoint SHA-256, split-manifest SHA-256, train-id and val-id SHA-256, hyperparameters, val and baseline metrics, and library versions.

### Results

| Model | Split | Macro-F1 | Weighted-F1 | Macro balanced accuracy | Macro AUROC |
|---|---|---|---|---|---|
| Dummy `most_frequent` (fit on train) | val | 0.000 | 0.000 | 0.500 | — |
| Dummy `stratified` | val | 0.274 | — | — | — |
| Dummy `uniform` | val | 0.309 | — | — | — |
| EfficientNet-B0, threshold 0.5 | val | 0.746 | 0.865 | 0.847 | 0.912 |
| EfficientNet-B0, val-tuned thresholds | val | 0.759* | 0.873* | 0.841* | 0.912 |
| **EfficientNet-B0, val-tuned thresholds** | **test (one-time)** | **0.720** [0.651–0.778] | **0.830** [0.795–0.864] | **0.817** [0.779–0.856] | **0.935** |
| Dummy baselines (best of 3) | test | 0.297 | 0.427 | 0.515 | — |

\*Optimistic: the thresholds were tuned on this same VAL set. Test brackets are bootstrap 95% CIs from 2000 resamples. At threshold 0.5 the test macro-F1 is 0.717.

| Test, per label (n=261) | Support | Precision | Recall | F1 | AUROC |
|---|---|---|---|---|---|
| Rust | 101 | 0.949 | 0.931 | **0.940** | 0.988 |
| Phoma | 121 | 0.840 | 0.826 | **0.833** | 0.929 |
| Miner | 31 | 0.864 | 0.613 | **0.717** | 0.957 |
| Cercospora | 18 | 0.389 | 0.389 | **0.389** | 0.867 |
| *no annotated symptom* (derived) | 41 | 0.932 | 1.000 | 0.965 | — |

Test subset accuracy is 0.739, micro-F1 0.832 and Hamming loss 0.085. Confusion matrices are in `confusion_matrix_val.png` and `confusion_matrix_test.png`.

The test run checked the checkpoint, split and train-id hashes before unlocking the split, and it refuses to run a second time (tested). Training also refuses to re-run once `test_metrics.json` exists. **No model change was made after seeing the test results.**

**`predict_health(image, device="cpu")`** takes a path or an RGB array and returns:
- `predicted_class` (top detected stress, or `no_annotated_symptom`), `remedy_key` and `confidence`, with its definition;
- per-class `probabilities` (independent; they don't sum to 1) and `detected_stresses`;
- `thresholds`, `model_id` and 6 domain `caveats`.

It runs deterministically on CPU, and torch is imported lazily.

## 3. Pipeline and Streamlit integration

**`report.py` (report v5.1)**, in `analyze_leaf` / `analyze_leaf_with_visuals(..., use_health=True)`:
- **Classifier:** runs only on **accepted** leaves, and only when the checkpoint exists. It classifies the same image the SPAD model saw (full photo or detector crop).
- **Remedy advisory:** `remedy_advisory` calls `get_remedy(d["remedy_key"], confidence=p, min_confidence=threshold)` for **each detected stress**. When nothing is detected it makes one `get_remedy(None)` call, which returns `NO_VERIFIED_DISEASE_DIAGNOSIS`. Those are the only two call sites (tested). No input comes from SPAD or from the coffee `health_label_raw` column (tested).
- **Module status:** `unenabled_modules` keeps `species_identification`, `nutrient_deficiency` and `environmental_sensors` as `NOT_ENABLED_PENDING_VERIFIED_DATA`. Coverage marks stress classification as `ACTIVE_VERIFIED_IN_DOMAIN`, with the locked-test evidence, and the remedy lookup as `ACTIVE_VERIFIED`.
- **Rejected or SPAD-QC-failed inputs:** `health_classification` and `remedy_advisory` are `null`.
- **Default `build_report(...)`** without `health_enabled` produces the unchanged Phase 5 v5.0 report, so `test_phase5_pipeline.py` passes **unmodified**.
- **Markdown:** `report_to_markdown` adds a *Coffee leaf stress classification (BRACOL)* section (probability and threshold table, locked-test metrics, caveats) and a *Remedy & management advisory* section (steps, sources, safety disclaimer).
- **CLI:** gains `--no-health`.

**`app/streamlit_app.py`:**
- **Disease classification card:** predicted class metric, confidence, a probability-bar table with thresholds, locked-test metrics, the Arabica domain note and a caveats expander.
- **Remedy & management advisory:** for each matched stress, tabs for cultural steps, scouting, management classes and sources (DOI links), plus a safety-disclaimer warning. Otherwise it shows the status code.
- **Sidebar toggle:** turns the classifier on or off; it is disabled when there is no checkpoint.
- **Unchanged:** `@st.cache_resource` (now also loads the classifier), temp-file cleanup and offline mode.

**End-to-end check on coffee TRAIN leaf `cof_1`:**
- **Result:** accepted, SPAD 52.535 (unchanged), stress result `no_annotated_symptom`, so the advisory status is `NO_VERIFIED_DISEASE_DIAGNOSIS` and no remedy is returned.
- **Caution:** Rust probability was 0.607 against a 0.65 threshold. That is close, on a camera and setup the model was never validated on.

## 4. Honest limitations

1. **Cercospora is unreliable:** test F1 0.39, from 18 test leaves and 91 in train. Treat any Cercospora detection with caution.
2. **"no annotated symptom" scored almost perfectly** (test F1 0.965, recall 1.0). That may mean the empty-annotation leaves are visually clean, or it may be a shortcut such as a different capture batch. This is unverified, and it is still **not** a healthy verdict.
3. **Not validated on our coffee SPAD photos.** There is no disease ground truth for them, and the `cof_1` near-threshold Rust score shows how domain shift can push a score close to a detection.
4. **Labels are derived from detection boxes,** and the two Roboflow exports disagree on 411 leaves. The annotation noise is unknown.
5. **Training is not bit-reproducible:** MPS isn't deterministic, so re-training can differ slightly. Inference on CPU is deterministic.
6. **Licence:** CC BY 4.0 is stated by the exports but not independently verified.

## 5. Guardrails and test changes

- **Unchanged frozen files:** `git diff 9bc90c1` is empty for `models/tabular_svr_rbf.joblib` (hash-checked), `spad_candidate.json`, `coffee_splits.csv`, `coffee_features.csv`, `src/leaf_health/{models,preprocessing,validation}`, `scripts/phase2*/3*/4a*`, and every pre-existing test file, including `test_phase5_pipeline.py`.
- **`tests/test_phase5_remedies.py`:** only the **3 tests you approved** changed:
  1. `test_remedies_not_wired_into_pipeline_or_app` became `test_remedies_wired_only_via_verified_bracol_diagnosis`. It checks that the app and visuals don't import remedies and that `report.py`'s only `get_remedy` calls are `d["remedy_key"]` and `None`.
  2. The pipeline and app SHA-256 pins were updated to the Phase 4B versions.
  3. The git-diff check no longer covers `pipeline/` and the app, and ignores added files. Modifying or deleting any other frozen file still fails.

  The other 80 tests in that file are unchanged.
- **Remedy module:** unchanged. Its files are now SHA-256-pinned in the new test file.
- **New test file:** `tests/test_phase4b_bracol_integration.py` has 29 tests:
  - **Split and locks:** config honesty; manifest lock and no leakage; manifest bytes match the raw files; BRACOL test lock; coffee test lock; only one `allow_bracol_test=True` call and no `allow_test` in new code.
  - **Classifier:** preprocessing only changes geometry; candidate and test-metric hashes match; the test run refuses a re-run; `predict_health` schema, consistency and determinism (path input equals array input); a sanity check on val Rust leaves.
  - **Pipeline:**
    - The default report is unchanged.
    - A detected disease gets a grounded remedy, and multiple stresses get one lookup each.
    - No symptom gets no remedy; rejected or SPAD-QC-failed inputs get nothing.
    - `get_remedy` receives only classifier keys.
    - No new code reads `health_label_raw`.
    - Mocked `analyze`.
  - **App:** compiles; imports load neither torch nor transformers; initial render shows the toggle; the full sample flow shows both new sections.
  - **Frozen hashes:** checked.

## How to run

```
PYTHONPATH=src .venv/bin/python scripts/phase4b_01_bracol_audit_split.py      # refuses to change the locked split
PYTHONPATH=src .venv/bin/python scripts/phase4b_02_train_bracol.py            # refuses after the test evaluation
PYTHONPATH=src .venv/bin/python scripts/phase4b_03_bracol_test_eval.py        # one-time; already run, now refuses
HF_HUB_OFFLINE=1 .venv/bin/streamlit run app/streamlit_app.py
HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m leaf_health.pipeline.report <image> [--no-health]
```
