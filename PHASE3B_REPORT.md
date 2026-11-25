# Phase 3B: One-Time Locked Test Evaluation (Option A: strict frozen model only)

**Date:** 2026-11-25 · **Model:** `svr_rbf` (frozen in Phase 3A) · **Test set:** 63 leaves, unlocked once

## Summary

On the 63 locked test leaves, the frozen SVR model estimates SPAD with:

- **MAE 4.56** (95% CI 3.65–5.55)
- **RMSE 5.97** (95% CI 4.85–7.09)
- **R² 0.885** (95% CI 0.824–0.923)
- **Bias +0.43**

That is close to the train-CV result (MAE 4.10) and the validation result (MAE 4.17). The test MAE is 0.39 SPAD higher than validation. This matches the mild optimism expected from choosing the model on validation, and the validation MAE sits inside the test confidence interval.

The end-to-end `predict_spad()` path reproduces the feature-table predictions exactly, to within 4.8 × 10⁻⁴ (rounding). No QC flag was triggered on any test image.

The model was not modified, refit or re-tuned after test results were seen. No other model was evaluated on test.

---

## 1. Frozen model and integrity verification (before unlock)

`scripts/phase3b_test_eval.py` runs every check below and aborts on the first failure. All passed, and they are recorded in `test_metrics_svr_rbf.json` under `integrity_checks`.

| # | Check | Result |
|---|---|---|
| 1 | `coffee_splits.csv` SHA-256 matches the lock in `coffee_splits.meta.json` | PASS |
| 2 | `spad_candidate.json` is `svr_rbf` with `frozen_candidate_for_phase3B: true` | PASS |
| 3 | Candidate artefact is `models/tabular_svr_rbf.joblib` | PASS |
| 4 | Candidate `split_manifest_sha256` matches the current manifest | PASS |
| 5 | Target is `spad_mean_computed`; `n_train` is 298 | PASS |
| 6 | Candidate `train_ids_sha256` matches the 298 train IDs | PASS |
| 7 | Candidate `feature_names` matches the 103 Phase 2 feature columns | PASS |
| 8 | Joblib pipeline `repr` matches the candidate `estimator` string | PASS |
| 9 | Joblib hyperparameters match the candidate (C=100, ε=2.0, γ=0.001) | PASS |
| 10 | `StandardScaler` was fit on exactly the 298 train rows (count and mean) | PASS |
| 11 | Candidate feature ranges equal the train-only min/max | PASS |
| 12 | The artefact reproduces the Phase 3A val predictions to within 1e-9, so it is the exact model that was reviewed | PASS |

SHA-256 values recorded at evaluation time:

| File | SHA-256 |
|---|---|
| `models/tabular_svr_rbf.joblib` | `db1955d3221084a5a49f29a0bd0a2adf5f15c48e2bf3d9e5f10b80ddec06482a` |
| `models/spad_candidate.json` | `2506964e7fd82251b9ef892cfb3c6131a05b914c806438fe57c57886dc833825` |
| `data/processed/coffee_splits.csv` | `3f3370683c1d296fdbff97e2c3cefa7467d0e87537d0224262e07a0bf0a4f750` |
| `data/processed/coffee_features.csv` | `a1afc28c90989df2080caab3ef9fd509dc92ddb21f08e0e7010ed7ce73f8d21a` |

`tests/test_phase3b_test_eval.py` checks these hashes against the files on disk, so any later change to the model, candidate metadata or split lock fails the test suite.

### How the test unlock is contained

- There is exactly **one** call `get_split_ids("test", allow_test=True)` in the codebase. It is in `scripts/phase3b_test_eval.py`, line 106.
- A new AST-based test confirms that no other file under `src/` or `scripts/` makes such a call.
- `src/leaf_health/models/` and `scripts/phase3_*` were not touched. The Phase 3A static leakage guard is unmodified and still passes (its glob, `phase3_*.py`, does not match `phase3b_*`).
- The script refuses to run a second time once its outputs exist. I confirmed this: a re-run exits with code 1.

## 2. Locked test metrics (n = 63)

### Overall

| Metric | Value | 95% bootstrap CI |
|---|---|---|
| MAE | **4.56** | 3.65 – 5.55 |
| RMSE | **5.97** | 4.85 – 7.09 |
| R² | **0.885** | 0.824 – 0.923 |
| Max error | 16.79 (cof_172) | – |
| Bias (pred − true) | +0.43 | – |

The bootstrap resamples leaves with replacement 5,000 times (seed 20261124) and reports percentile intervals.

### Stratified by within-leaf reading spread (threshold std = 7.19)

| Stratum | n | MAE | RMSE | R² | Bias | Max error |
|---|---|---|---|---|---|---|
| Low-variance (std ≤ 7.19) | 54 | 4.51 | 5.97 | 0.883 | +0.70 | 16.79 |
| High-variance (std > 7.19) | 9 | 4.89 | 5.96 | 0.16* | −1.15 | 10.11 |

\*R² is not meaningful for 9 leaves concentrated in a narrow SPAD range (18–41). The MAE and RMSE of the two strata are similar. As in Phase 3A, error is unrelated to reading spread: Spearman ρ(|residual|, std) = −0.05 on test, against +0.07 on val.

### Generalisation: train CV vs val vs locked test

| Evaluation | n | MAE | RMSE | R² | Bias | Max error |
|---|---|---|---|---|---|---|
| Train 5-fold GroupKFold CV (mean ± sd) | 298 | 4.10 ± 0.41 | 5.62 ± 0.85 | 0.895 ± 0.026 | – | – |
| Val (selection set) | 64 | 4.17 | 5.81 | 0.894 | −0.21 | 21.52 |
| **Locked test (one-time)** | **63** | **4.56** | **5.97** | **0.885** | **+0.43** | **16.79** |

How to read this:

- **The gap is within noise.** Test MAE is about 0.4–0.5 SPAD higher than CV and validation. The CV MAE, the validation MAE, and the validation CI from Phase 3A (3.25–5.18) all overlap the test CI (3.65–5.55).
- **There is no sign of overfitting or a split mismatch.** R² is nearly unchanged (0.895 → 0.894 → 0.885).
- **The small rise matches selection optimism.** About 20 configurations were compared on validation, and with 63 leaves the sampling spread is about ±1 SPAD.

## 3. End-to-end `predict_spad` parity and QC on test images

| Item | Result |
|---|---|
| Images processed end-to-end | 63 / 63 |
| Max \|feature-table prediction − `predict_spad` prediction\| | 4.8 × 10⁻⁴ (tolerance 1e-3) |
| Mean \|difference\| | 2.8 × 10⁻⁴ |
| End-to-end MAE / R² | 4.564 / 0.885 (identical to the table path) |
| `segmentation_failure` | 0 |
| Non-blocking segmentation flags | 0 |
| Images with `n_features_out_of_train_range` > 0 | 0 |
| `prediction_outside_train_target_range` | 0 |

The residual difference between the two paths comes from rounding: `predict_spad` rounds to 3 decimals, and the Phase 2 feature CSV stores about 8 significant digits.

One test leaf has a measured SPAD outside the training target range [8.6, 69.92]: **cof_401** at 6.26. The model QC cannot detect this, because it only sees the prediction (21.8), which is inside the range. See section 4.

## 4. Test error analysis

Saved in `reports/phase3_spad/`:

- `test_diagnostics_svr_rbf.png`: predicted vs actual, residuals vs predicted, and |residual| vs reading std.
- `worst10_test_svr_rbf.jpg` and `worst10_test_svr_rbf.csv`.

### Is there high-SPAD compression above 60 on test?

**Yes, in direction, but there is no hard ceiling.**

| SPAD band (true) | Test n | Test MAE | Test bias | Val n | Val MAE | Val bias |
|---|---|---|---|---|---|---|
| [0, 20) | 12 | 5.71 | **+4.95** | 10 | 3.36 | +2.22 |
| [20, 40) | 10 | 4.65 | −0.24 | 12 | 6.22 | −1.25 |
| [40, 60) | 30 | 4.08 | +0.38 | 30 | 3.21 | +1.08 |
| [60, 100) | 11 | 4.55 | **−3.72** | 12 | 5.18 | −4.42 |

- **Above 60:** 8 of 11 test leaves are under-predicted, with mean bias −3.7, the same sign and similar size as on validation (−4.4). The largest cases are cof_298 (64.0 → 52.7) and cof_294 (64.9 → 55.8). Several leaves are still predicted at 62–65, so the description "plateaus at ~58" in Phase 3A was too strong. The accurate statement is that the model systematically under-estimates very dark green leaves.
- **Below 20:** test shows the mirror effect at the low end, with bias +4.95. The model pulls estimates for very yellow or necrotic leaves upward.
- **Overall:** both effects together form a regression toward the mean. The OLS slope of predicted on true is 0.85 on test, against 0.90 on validation.

### Worst-10 and extreme outliers

All 10 worst leaves have clean segmentation and no QC flags. Six test leaves have |residual| > 10.

| Leaf | True | Pred | Resid | Reading std | Note |
|---|---|---|---|---|---|
| cof_172 | 38.9 | 55.7 | +16.8 | 1.3 | Visibly uniform deep-green leaf with a consistent low reading. Image and label disagree; colour cannot explain it. Possibly a measurement or recording issue. **Not changed.** |
| cof_401 | 6.26 | 21.8 | +15.5 | 0.7 | Heavily necrotic yellow and brown leaf, below the training minimum (8.6). The model cannot extrapolate below the training range. |
| cof_165 | 53.8 | 66.3 | +12.4 | 3.3 | Dark green leaf over-predicted. This is the counter-example to the high-end compression. |
| cof_198 | 40.7 | 52.5 | +11.8 | 1.7 | Green leaf with a hole. Image and label disagree, similar to cof_172. |
| cof_298 | 64.0 | 52.7 | −11.3 | 2.7 | High-SPAD compression. |
| cof_376 | 18.2 | 28.3 | +10.1 | 9.1 | High-variance, mottled yellow-green leaf. |
| cof_362 | 27.9 | 18.0 | −10.0 | 18.2 | Highest reading spread in the worst-10 (std 18.2). Uneven chlorosis, so the 5 meter spots may not represent the whole leaf. |
| cof_391 | 10.7 | 20.6 | +9.9 | 1.1 | Low-end compression. |
| cof_294 | 64.9 | 55.8 | −9.1 | 2.5 | High-SPAD compression. |
| cof_311 | 58.4 | 49.7 | −8.7 | 0.8 | Dark green leaf under-predicted. |

**Pattern:** the residual cases mostly fall into three groups:
- the two ends of the SPAD range (regression to the mean);
- green leaves whose recorded SPAD is low for their appearance (cof_172, cof_198);
- spatially uneven chlorosis.

Just as with cof_261 in validation, no label or prediction was altered.

## 5. Tests

Commands:

```
.venv/bin/python scripts/phase3b_test_eval.py     # one-time; ~10 s; now refuses to re-run
.venv/bin/python -m pytest
```

Result: **117 passed, 0 failed** (4.6 s). That is the 111 Phase 1, 2 and 3A tests, all unmodified, plus 6 new Phase 3B tests.

New tests in `tests/test_phase3b_test_eval.py` (read-only on saved outputs; nothing is fit):

| Test | Verifies |
|---|---|
| `test_exactly_the_63_locked_test_ids_with_finite_predictions` | Output has 63 unique IDs, equal to the manifest test IDs, with finite predictions on both paths |
| `test_e2e_predict_spad_matches_feature_table` | No segmentation failures; \|table − end-to-end\| ≤ 1e-3 |
| `test_reported_metrics_match_saved_predictions` | JSON metrics recompute from the CSV; strata sum to 63; 5,000 bootstrap resamples; CI contains the point estimate |
| `test_frozen_model_unchanged_since_evaluation` | All integrity checks passed; joblib, candidate and manifest hashes are unchanged since evaluation |
| `test_test_unlock_confined_to_phase3b_script` | AST scan finds exactly one `allow_test=True` call, in `phase3b_test_eval.py` |
| `test_live_predict_spad_reproduces_saved_test_prediction` | A live `predict_spad` call on one test image reproduces the saved value exactly |

## 6. Output files

```
scripts/phase3b_test_eval.py                     the only test-unlocking code
tests/test_phase3b_test_eval.py
reports/phase3_spad/test_metrics_svr_rbf.json    metrics, CIs, strata, parity, QC, compression, hashes, integrity log
reports/phase3_spad/test_predictions_svr_rbf.csv per-leaf: true, pred (table + e2e), residual, std, QC flags
reports/phase3_spad/test_vs_cv_val_svr_rbf.csv   CV / val / test comparison
reports/phase3_spad/test_diagnostics_svr_rbf.png
reports/phase3_spad/worst10_test_svr_rbf.{jpg,csv}
```

## 7. Final assessment of Phase 3

**Phase 3 (SPAD estimation) is complete. The frozen model generalises to unseen leaves at about 4.6 SPAD MAE (R² 0.885).**

What this result supports:

- **SPAD can be estimated from a phone photo** of a single detached coffee leaf on light paper, with typical error of about ±4.6 SPAD units against measured SPAD-meter readings. The test CI is 3.6–5.5.
- **The evaluation is honest:** the model was fixed before the test split was opened; the split is grouped by near-duplicates; and test was used exactly once.
- **The packaged inference path matches the evaluated path exactly**, and its QC catches segmentation failures.

Known limitations:

1. **Regression toward the mean.** Very dark green leaves (true > 60) are under-estimated by about 4 SPAD on average, and very chlorotic leaves (< 20) are over-estimated by about 5. Estimates at the extremes should be read as "≥ ~60" or "≤ ~20" rather than as exact values.
2. **No extrapolation below 8.6 or above 69.9 SPAD.** The QC flags only the prediction, not the true value, so a leaf below the training range (for example cof_401 at 6.3) gets a plausible-looking estimate of about 22.
3. **Narrow domain.** One species (coffee), one phone (realme 9), light neutral paper, indoor light, detached leaves photographed top-down. Other species, cameras, backgrounds, lighting or leaves on the plant are untested. The feature-range QC is only a partial guard against these.
4. **Small test set.** n = 63, and only 9 high-variance leaves, so the CI half-width is about ±1 SPAD MAE.
5. **Label noise caps achievable accuracy.** Within-leaf reading spread is large for some leaves (std up to 18), and some leaves have recorded SPAD values that disagree with their appearance (cof_172, cof_198, and cof_261 in validation). No labels were altered.
6. **Open data provenance items** from Phases 1 and 2 are still unresolved: dataset licence (PENDING_VERIFICATION), SPAD meter model, and source paper. `health_label_raw` was never used and remains UNVERIFIED.

Housekeeping: there are two commits on branch `phase3-spad`: Phase 3A in `c7b3fc4`, and the Phase 3B script, tests and outputs in `2688cbc` (its message says WIP). Only this report (`PHASE3B_REPORT.md`) is not yet committed. Model weights stay git-ignored.

**Stopping here.** The model will not be modified in response to these results, and Phase 4 will not start until you review this report.
