# Phase 3A Report: SPAD Regression Development & Validation (Test Set Locked)

**Project:** AI-Based Leaf Health Analysis System
**Dates:** 2026-11-24 → 2026-11-25
**Status:** ✅ **Phase 3A complete.** All 111 tests pass. 🔒 **The test split was never unlocked, inspected or evaluated.** Phase 3B and Phase 4 have not started.

**Recommendation (§8):** freeze **`svr_rbf`** (StandardScaler + RBF-SVR on the 103 colour/texture features) as the single model for the one-time locked test evaluation.

---

## 0. Guardrails: how they were enforced

| Rule | Enforcement |
|---|---|
| Test split locked | `src/leaf_health/models/data.py::load_dev_frame` drops `split == "test"` rows immediately after reading the (hash-verified) manifest and feature CSV. Nothing downstream receives them. `get_split_ids` is never called. Tests check: no test ids in the dev frame; `get_split_ids` monkeypatched to raise while loading; static scan finds no test-unlock flag in `src/leaf_health/models/` or `scripts/phase3_*`; the CNN crop cache contains only train+val ids. |
| Fit on train only | All preprocessing sits inside `sklearn.Pipeline`, re-fit per GroupKFold fold. Tested: every saved scaler has `n_samples_seen_ == 298` and `mean_` equal to the train-feature mean, not the train+val mean. CNN target standardisation uses train mean/std. Sample weights are computed from train rows. Fusion weights are fit on train OOF predictions. Each candidate's metadata records a SHA-256 of the 298 train ids. |
| Hyperparameters on train only | `GridSearchCV` with 5-fold `GroupKFold(groups=dup_group)` on train. CNN epoch count chosen by train CV. Top-2 ablation models chosen by train CV. |
| `health_label_raw` | Not loaded into the modelling frame (tested), not used, not interpreted. |
| No greenness proxy | Inputs are only the Phase 2 per-channel colour statistics and GLCM texture (tested by name). Targets are measured SPAD-meter values. |
| Split lock | `coffee_splits.csv` is unchanged, and its SHA-256 still matches `coffee_splits.meta.json` (tested). cof_271/cof_291 remain together in train. |
| Model binaries out of Git | `.gitignore` now ignores `models/*.joblib`, `*.pt`, `*.pth`, `*.onnx`, `*.npz`. `models/*.json` metadata stays tracked. `git add -n` confirms only the 4 JSON files would be added from `models/`. I also whitelisted `data/processed/coffee_splits.meta.json`, which was previously ignored, so the split hash lock is versioned with the manifest. |

---

## 1. Data and protocol
- **Development set:** 362 leaves = **train 298** (297 groups) + **val 64**. Features are the 103 Phase 2 columns (24 RGB, 19 HSV, 24 LAB, 36 GLCM).
- **Primary target:** `spad_mean_computed`.
- **Variance strata:** low-variance means `spad_reading_std ≤ 7.19`; high-variance means `> 7.19`. Train has 23 high-variance leaves, **val only 6**, so high-variance val metrics are very noisy.
- **CV:** 5-fold `GroupKFold` on train. It is deterministic, and the same folds are used for tuning, OOF predictions, CNN CV and fusion.
- **Model selection metric:** MAE.
- **Metrics:** `src/leaf_health/models/metrics.py` reports MAE, RMSE, R², max error and bias, overall and per variance stratum.

## 2. Models and hyperparameters (all tuned on train GroupKFold)

| Model | Search grid | Selected |
|---|---|---|
| DummyRegressor (mean) | — | train mean |
| Ridge | α ∈ 10^[−3…4] (15 values) | α = 10 |
| ElasticNet | α ∈ 10^[−3…1] (9) × l1_ratio {0.1, 0.3, 0.5, 0.7, 0.9, 1} | α = 0.1, l1 = 0.1 |
| **SVR (RBF)** | C {1, 3, 10, 30, 100, 300} × ε {0.1, 0.5, 1, 2} × γ {scale, 0.001, 0.003, 0.01, 0.03} | **C = 100, ε = 2.0, γ = 0.001** |
| Random Forest (500 trees, seed fixed) | max_features {0.2, 0.33, 0.5, 1} × min_samples_leaf {1, 2, 4, 8} | 0.2, 1 |
| Extra Trees (500 trees, seed fixed) | same | 1.0, 4 |
| HistGradientBoosting (300 iters, no early stop) | lr {0.03, 0.06, 0.1} × leaves {7, 15, 31} × min_leaf {5, 10, 20} × l2 {0, 1} | 0.03, 15, 20, 1.0 |
| ResNet18 (ImageNet weights) | fixed config, epoch count chosen by train CV | E* = 24 of 30 |

**SVR grid-edge check:** ε and γ landed on grid edges. Re-tuning on an extended grid (C up to 3000, ε up to 5, γ down to 1e‑4) on **train CV only** gave CV MAE 4.098 ± 0.427, against 4.100 ± 0.410 for the original. The optimum is a flat C–γ ridge, so the original model is kept.

## 3. Results: 5-fold train CV and validation (`reports/phase3_spad/model_comparison_val.csv`)

| Model | CV MAE (mean ± sd) | CV RMSE | CV R² | **Val MAE** | Val RMSE | Val R² | Val max err | Val bias | Val MAE low-var (n=58) | Val MAE high-var (n=6) |
|---|---|---|---|---|---|---|---|---|---|---|
| Dummy (mean) | 15.34 ± 0.51 | 17.43 | −0.00 | 15.46 | 17.83 | −0.00 | 36.66 | −0.19 | 15.78 | 12.32 |
| Ridge | 4.20 ± 0.47 | 5.76 | 0.89 | 4.38 | 6.09 | 0.884 | 21.51 | −0.41 | 4.32 | 4.92 |
| ElasticNet | 4.20 ± 0.47 | 5.79 | 0.89 | 4.41 | 6.08 | 0.884 | 21.90 | −0.35 | 4.44 | 4.18 |
| **SVR (RBF)** | 4.10 ± 0.41 | 5.62 | 0.89 | **4.17** | **5.81** | **0.894** | 21.52 | −0.21 | 4.23 | 3.55 |
| Random Forest | 4.05 ± 0.31 | 5.43 | 0.90 | 4.52 | 6.02 | 0.886 | 17.66 | +0.30 | 4.70 | 2.76 |
| Extra Trees | **4.01 ± 0.31** | 5.44 | 0.90 | 4.46 | 6.05 | 0.885 | 17.98 | +0.32 | 4.60 | 3.13 |
| HistGB | 4.16 ± 0.23 | 5.64 | 0.89 | 4.69 | 6.37 | 0.872 | 24.50 | +0.47 | 4.72 | 4.42 |
| CNN ResNet18, epoch 24 (train-CV chosen) | 4.32 ± 0.52 | 6.04 | 0.88 | 5.28 | 6.75 | 0.857 | 19.14 | **+3.53** | 5.45 | 3.64 |
| CNN ResNet18, epoch 19 (best-val ckpt, ⚠ optimistic) | (same CV) | | | 4.63 | 6.16 | 0.881 | 20.84 | +0.46 | 4.53 | 5.60 |
| Blend SVR + CNN (w_tab = 0.65 on train OOF) | OOF MAE 4.01 | | | 4.13 | 5.62 | 0.900 | 20.69 | +1.10 | 4.19 | 3.54 |
| Stack (non-negative LR on train OOF) SVR + CNN | — | | | 4.06 | 5.59 | 0.902 | 20.55 | +0.75 | 4.13 | 3.38 |
| Blend ExtraTrees + CNN (w = 0.70) | OOF MAE 3.91 | | | 4.22 | 5.76 | 0.896 | 18.31 | +1.28 | 4.41 | 2.36 |

**Main findings:**
1. **Image-based SPAD estimation works on this domain.** Every real model cuts MAE from about 15.4 (no skill) to about 4.0–4.5 SPAD, with R² ≈ 0.89.
2. **The tabular models are statistically indistinguishable on CV.** Their CV MAE spans 4.01–4.20, within about one fold-sd.
3. **Paired bootstrap on val (5,000 resamples, `paired_bootstrap_vs_svr_val.csv`):**
   - Versus SVR, the val-MAE differences are: Extra Trees +0.29 [−0.22, +0.80]; RF +0.35 [−0.11, +0.81]; Ridge +0.21 [−0.18, +0.59]; stack SVR+CNN −0.11 [−0.45, +0.22]. **None is significant.**
   - The **CNN alone is significantly worse**: +1.11 [+0.12, +2.12].
4. **SVR's own val MAE of 4.17 has a 95% bootstrap CI of [3.25, 5.18].** With 64 leaves, val can only resolve differences of about ±0.5 SPAD.

## 4. High-variance ablation (`ablation_results.csv`, `ablation_meta.json`)
Run on the top-2 models by **train** CV (Extra Trees, Random Forest), re-tuned per variant on train, and always scored unweighted on val against `spad_mean_computed`:

| Model | Variant | Val MAE | Val RMSE | low-var MAE (58) | high-var MAE (6) |
|---|---|---|---|---|---|
| Extra Trees | A unweighted mean target | **4.46** | **6.05** | **4.60** | 3.13 |
| Extra Trees | B inverse-variance weights 1/(std² + 1), mean-normalised (ESS 163/298) | 4.54 | 6.08 | 4.65 | 3.54 |
| Extra Trees | C median-of-5 target | 4.53 | 6.21 | 4.67 | 3.13 |
| Random Forest | A unweighted | 4.52 | 6.02 | 4.70 | **2.76** |
| Random Forest | B weighted | **4.51** | **5.99** | **4.51** | 4.55 |
| Random Forest | C median-of-5 | 4.69 | 6.27 | 4.82 | 3.46 |

**Conclusion:** neither weighting nor the median target helps reliably. Changes are within ±0.1 MAE, except for a small consistent loss from the median target, and the high-variance column rests on 6 leaves. The diagnostics agree: **|residual| is unrelated to within-leaf reading spread** (Spearman ρ = 0.07 for SVR), and high-variance leaves are predicted no worse than the rest. Keeping all 50 high-variance leaves and using the plain mean target, as you decided, is supported.

## 5. CNN details (`cnn_meta.json`, `cnn_learning_curves.png`, `cnn_cv_fold_curves.csv`)
- **Input:** leaf crop (eroded mask, background set to the ImageNet mean, square pad, 224 px).
- **Backbone:** torchvision **ResNet18 with `IMAGENET1K_V1` weights, downloaded once from download.pytorch.org** (45 MB, torch hub cache). Head: Dropout(0.2) + Linear.
- **Training:**
  - Loss: SmoothL1 (β = 0.25 on train-standardised target).
  - Optimiser: AdamW (lr 3e‑4, wd 1e‑4), cosine schedule over 30 epochs, batch 32, seed 20261124, on the **MPS** device.
  - Total run: 533 s.
- **Augmentation:** geometry only (h/v flips, 90° rotations, scale 0.9–1.1, ±5% shift). **No colour, brightness or hue jitter.** A test confirms a constant-colour image keeps its colour.
- **Protocol:** E* = 24 was chosen by train-CV OOF MAE. The model at E* is the unbiased val estimate. The best-val checkpoint (epoch 19) is reported but is optimistic because val chose it.
- **Observed problems:**
  - **Unstable validation curve.** Val RMSE spiked to 19.7 at epoch 15, and CV fold held-out MAE varied between 3.6 and 5.2.
  - **Strong positive bias** at E* (+3.5 SPAD).
  - Likely causes: small data (238–298 images), BatchNorm statistics on small batches, and MPS non-determinism. Bit-exact retraining is only expected on CPU. Inference, which runs on CPU, is deterministic (tested).
  - The CNN underperforms the 103 hand-crafted features. Its only useful role was as a minor, non-significant fusion partner.

## 6. Validation error analysis (`reports/phase3_spad/`)
Files:
- `val_diagnostics_top_models.png`: predicted vs actual, residual vs prediction, and |residual| vs reading std, for the stack, SVR, Extra Trees and CNN.
- `worst10_val_<model>.jpg/.csv`: the 10 worst validation errors with image, mask overlay, true, predicted, residual and reading std.

Findings for SVR:
1. **The high end is compressed.** Leaves measured at 60–70 are predicted at about 54–58 (e.g. cof_187 69.3 → 57.5; cof_188 67.4 → 57.5). Deep-green leaves look alike in RGB, and colour appears to saturate at high chlorophyll. This is the main systematic error and an inherent limit of RGB photos.
2. **Some uniformly dark-green leaves measured in the low 40s** are over-predicted (cof_184 42.3 → 57.9; cof_194 44.0 → 57.5). This is consistent with SPAD varying in ways colour doesn't capture (leaf thickness, where the meter was clipped).
3. **The largest error is cof_261:** a visibly yellow leaf measured at 39.9 and predicted at 18.4 (residual −21.5). It is an outlier against the image–SPAD relationship of the rest of the data. Possible causes are the meter position (e.g. greener patches) or a label issue. **Flagged, not altered.**
4. **cof_366** (the necrotic leaf with Phase 2's low-chroma-margin flag) is over-predicted by 12. Necrotic tissue is the hardest case.
5. **Bias is near zero for SVR** (−0.21). Residuals have no trend in the 10–55 range.

## 7. Interpretability: permutation importance on val (`permutation_importance_*`)
For the SVR, with 30 repeats and the val MAE increase measured:
- **Single features** each matter little (top: `glcm_energy_d2_range` +0.11, `lab_a_iqr` +0.11, `rgb_B_p10` +0.10, `hsv_S_median` +0.10). The 103 features are highly redundant, so permuting one is compensated by its correlates. Single-feature rankings should not be over-read.
- **Feature groups, permuted jointly:**

| Group | n | Val MAE increase |
|---|---|---|
| **All colour (RGB+HSV+LAB)** | 67 | **+15.54** (back to no-skill level) |
| HSV | 19 | +4.44 |
| LAB | 24 | +4.17 |
| RGB | 24 | +2.48 |
| LAB b* (yellow–blue) | 8 | +1.04 |
| LAB a* (green–red) | 8 | +0.81 |
| LAB L* (lightness) | 8 | +0.64 |
| **GLCM texture** | 36 | **+0.58** |
| HSV hue (circular) | 3 | +0.02 |

**Interpretation:** SPAD estimation is driven by leaf **colour**, mainly saturation, green–red and yellow–blue opponency, and lightness, which is physiologically plausible for chlorophyll. Texture adds a small but real contribution (+0.58 MAE when removed). The circular hue summary adds essentially nothing beyond the other colour statistics.

## 8. Recommendation: the single frozen model for Phase 3B

**Freeze `svr_rbf`:**
- **Artefact:** `models/tabular_svr_rbf.joblib`.
- **Metadata:** `models/svr_rbf.json`, also copied to `models/spad_candidate.json` (`"frozen_candidate_for_phase3B": true`).
- **Configuration:** StandardScaler → SVR(RBF, C = 100, ε = 2.0, γ = 0.001), fit on the 298 train leaves.

Why:
1. **Best validation scores** of all non-optimistic single models: MAE 4.17, RMSE 5.81, R² 0.894, bias −0.21.
2. **Near-best train CV** (4.10 ± 0.41), statistically tied with the best (Extra Trees 4.01 ± 0.31). So it isn't a val-only winner.
3. **Simplest and most robust:**
   - One fitted pipeline, 166 KB, millisecond inference, fully deterministic, no GPU or pretrained weights.
   - The same feature pipeline already validated in Phase 2.
   - Built-in feature out-of-range QC.
4. **Fusion (SVR + CNN) is not recommended.** Its gain (−0.11 MAE) is not significant (95% CI [−0.45, +0.22]). It also doubles complexity and depends on a CNN with unstable training.

**Caveat:** SVR was compared against roughly 20 candidates on val, so its val score carries some selection optimism. The locked test evaluation provides the unbiased estimate.

**Proposed Phase 3B protocol, for your approval:**
1. Evaluate `models/spad_candidate.json` exactly as frozen (train-only fit) **once** on the 63 test leaves. Report MAE, RMSE, R², max error, bias, the low/high-variance strata, and bootstrap 95% CIs. No re-tuning afterwards.
2. **Decision for you:** whether to also report, as a clearly separate secondary result, an SVR with the same hyperparameters refit on train + val (362 leaves). The primary reported number would remain the frozen train-only model.

## 9. Inference packaging
- **API:** `src/leaf_health/models/predict.py::predict_spad(image_path, meta_path=models/spad_candidate.json)` runs `load_working_rgb` → `segment_leaf` → features (or crop, for the CNN) → model.
- **Returns:** `{"spad", "model", "ok", "qc": {segmentation_flags, mask_coverage, segmentation_failure, n_features_out_of_train_range, features_out_of_train_range, prediction_outside_train_target_range, finite}}`.
- **Failures:** a blocking segmentation failure (empty, tiny, full-frame or fragmented mask) returns `spad: null, ok: false`.
- **CLI:** `PYTHONPATH=src .venv/bin/python -m leaf_health.models.predict <image> [<meta.json>]`. `PYTHONPATH` is needed because the package is not pip-installed.
  - Example: cof_1 (a train leaf, measured 52.18) → 52.535, ok, 0 out-of-range features.
- **Metadata recorded:** exact feature names and order, train-only feature min/max, train target range, target definition, hyperparameters, seed, segmentation and preprocessing config, split-manifest SHA-256, train-id SHA-256, val metrics, library versions and intended domain. The same metadata exists for the alternates `extra_trees.json` and `cnn_resnet18_fixed_epoch.json`. All three are deterministic through the same entry point.

## 10. Tests

```bash
.venv/bin/python -m pytest                     # 111 passed
.venv/bin/python -m pytest tests/test_phase3_spad.py   # 17 passed
```

| Run | Result |
|---|---|
| Full suite | **111 passed**, 0 failed, 0 skipped (≈5 s) |
| Phase 1 + 2 tests | **94 / 94 still pass** |
| New `tests/test_phase3_spad.py` | **17 passed** |

New tests cover:
- **Metrics:** match scikit-learn; strata split at 7.19; NaN rejected; inverse-variance weights.
- **Leakage:**
  - The dev frame has 0 test ids and 298/64 rows.
  - `health_label_raw` is absent, and no feature name contains health, label or SPAD.
  - Loading works with `get_split_ids` booby-trapped.
  - Static scan finds no test-unlock flag in Phase 3 code.
  - The split hash lock still holds.
  - Every saved scaler was fit on exactly the 298 train rows (mean equals train mean, not train+val).
  - The CNN crop cache has no test ids.
- **CNN parts:** the crop masks background to the fill colour; augmentation is deterministic and colour-preserving; the forward shape is correct.
- **Candidate:** metadata (target, n_train, train-id hash, split hash, artefact exists).
- **Inference:** deterministic, finite and within 0–100 on two train images, with no segmentation failure. A blank-paper image returns `spad=None` with `segmentation_failure=True`.

## 11. Files added / modified

**Modified:**
- `.gitignore` (model binaries ignored; split lock tracked)

**Added: source** (`src/leaf_health/models/`):
- `__init__.py`, `data.py`, `metrics.py`, `tabular.py`, `cnn.py`, `predict.py`

**Added: scripts**:
- `scripts/phase3_01_tabular.py`
- `phase3_02_cnn.py`
- `phase3_03_analysis.py`
- `phase3_04_package.py`

**Added: tests**:
- `tests/test_phase3_spad.py`

**Added: models** (`models/`):
- `tabular_*.joblib` ×7 (git-ignored)
- `cnn_resnet18_{fixed_epoch,best_val_ckpt}.pt` (git-ignored, 45 MB each)
- `svr_rbf.json`, `extra_trees.json`, `cnn_resnet18_fixed_epoch.json`, `spad_candidate.json` (tracked)

**Added: reports and cache**:
- `reports/phase3_spad/` (2.6 MB): comparison tables, ablation, CV curves, OOF/val predictions, diagnostics, worst-10 sheets, permutation importance, bootstrap, CNN log
- `data/interim/cnn_crops_224.npz` (train+val crops only; git-ignored cache)

Reproduce:

```bash
.venv/bin/python scripts/phase3_01_tabular.py      # ~2 min
.venv/bin/python scripts/phase3_02_cnn.py          # ~9 min on M3 (MPS)
.venv/bin/python scripts/phase3_03_analysis.py
.venv/bin/python scripts/phase3_04_package.py --candidate svr_rbf --also extra_trees cnn_resnet18_fixed_epoch
```

## 12. Limitations, caveats and overfitting risks
1. **Small validation set (64 leaves, only 6 high-variance).** Val MAE CI is ±0.95. Model rankings among tabular models are not statistically resolvable, and the high-variance stratum metrics are anecdotal.
2. **Selection optimism.** About 20 configurations were compared on val. The recommended SVR was also near-best on train CV, which limits but doesn't remove this. Only the locked test gives an unbiased number.
3. **OOF stacking optimism.** Tabular OOF predictions use hyperparameters tuned on the same folds, and the CNN's E* was chosen on the same OOF predictions (non-nested). Fusion OOF scores are therefore slightly optimistic. This was one more reason not to recommend fusion.
4. **High-SPAD compression.** Predictions saturate at about 58 for leaves measured above 60. Expect under-estimation of very healthy, deep-green leaves.
5. **Domain.**
   - The model was trained on one species (coffee), one phone (realme 9), one paper background, indoor light and 4 capture days.
   - **It is not validated for other species, cameras, lighting, backgrounds, or attached in-field leaves.**
   - The predictor's QC flags (segmentation failure, out-of-range features, prediction outside the train target range 8.6–69.9) are a first guard, not a guarantee.
6. **CNN.** Unstable training on 298 images, MPS non-determinism, and a +3.5 bias at the train-CV epoch. It would need more data or stronger regularisation (e.g. frozen-backbone embeddings plus a linear head, or multiple seeds) to be competitive.
7. **Label noise.** 50 leaves have inconsistent meter readings, and cof_261 is a large unexplained outlier. The irreducible error from SPAD measurement itself is likely 2–3 units for many leaves.
8. **Still open from earlier phases:** dataset licence, the source paper, the SPAD meter model, and the meaning of `health_label_raw`.

## 13. Completion assessment
**Phase 3A is complete:**
- All six requested steps were executed on train/val only.
- The baseline, five tuned tabular families (plus ElasticNet), the ablation, the CNN, the fusion check, error analysis, interpretability, packaging and tests are all done.
- Hyperparameter-edge and statistical-significance checks were added to keep conclusions honest.

The test split remains locked and unseen.

**Stopping here.** Awaiting your review and explicit approval before unlocking the test set for the single Phase 3B evaluation of `svr_rbf`.
