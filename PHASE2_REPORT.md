# Phase 2 Report: Dataset Audit, Leakage-Free Splits, Segmentation, Feature Extraction

**Project:** AI-Based Leaf Health Analysis System
**Date:** 2026-11-24
**Status:** ✅ **Phase 2 complete, with caveats** (see §9). All 94 tests pass. Phase 3 has **not** been started.

**Guardrails kept:** no model was trained, no SPAD was predicted, and no greenness/vegetation-index proxy was created. `health_label_raw` was only counted, never interpreted. No original dataset file was modified (verified: 0 files changed in either the copy or the Desktop original). All Phase 1 tests still pass.

---

## 1. Step 1: `src/DATA COPY` inspection

### ⚠️ Path discrepancy
`src/DATA COPY` **does not exist**. The coffee copy is at:

```
src/leaf_health/DATA copy/          ← inside the Python package, lowercase "copy"
```

I used this exact, verified path and did **not** move it (≈1.4 GB). Its location inside the package directory is unusual. It is harmless because it is git-ignored and its name contains a space, so it is not importable. You may still prefer to move it to `src/DATA COPY/` or `data/raw/`. If you do, only `configs/paths.toml` needs to change.

### Exact layout
```
src/leaf_health/DATA copy/           1.4 GB total
├── .DS_Store
├── coffee.xlsx                      32 KB    (1 sheet, 425 rows + header)
├── Images.zip                       739 MB   (426 entries: Images/ + 425 jpgs, i.e. a duplicate of Images/)
└── Images/                          742 MB   425 files, all cof_<N>.jpg, N = 1…425, nothing else
```

- **Integrity vs original:** SHA-256 of all 427 non-`.DS_Store` files is **byte-identical** to `~/Desktop/Mini project /DATA`.
- **A further copy exists** at `~/Desktop/DATA copy.zip` (775 MB). Untouched.

### Changes for Step 1
| File | Change |
|---|---|
| `.gitignore` | Added `src/leaf_health/DATA copy/`, `src/DATA COPY/`, `*.zip`; whitelisted `data/processed/coffee_splits.csv` |
| `configs/paths.toml` | `coffee.root = "src/leaf_health/DATA copy"`. Added `[datasets.coffee_original]` (Desktop path with trailing space) for provenance. |
| `src/leaf_health/config.py` | Relative roots are now resolved against the **project root**, not the CWD. `LEAF_DATASET_<NAME>_ROOT` override unchanged. Whitespace never stripped. |
| `tests/test_config.py` | Expectations updated: `coffee` → in-project copy, trailing-space test moved to `coffee_original`, plus CWD-independence and `.gitignore` tests |
| `tests/test_dataset_access.py` | +2 tests: original still accessible, and copy == original (all image names and sizes, plus xlsx SHA-256) |

---

## 2. Step 2: Coffee dataset audit (`reports/phase2_audit/`)

Script: `scripts/phase2_01_audit.py`

### 2.1 Image integrity and capture
| Check | Result |
|---|---|
| Full OpenCV decode (not just headers) | **425 / 425 OK** |
| Resolution after EXIF orientation | **4000×3000 for all 425** (aspect 1.3333) |
| Stored orientation | 257 stored landscape; **168 stored portrait with EXIF rotate tags** (6: 91, 8: 77; also 3: 22). OpenCV's default decode applies the tag, and the project loader standardises on this. |
| Channels / dtype / mode | 3 / uint8 / RGB for all |
| File size | 1.43–2.71 MB (mean 1.83) |
| Clipped (255) pixels | max 0.001% of pixels, so no meaningful over-exposure |
| Camera (EXIF) | **realme 9** smartphone for all 425. f/1.75, 5.24 mm, flash did not fire, auto WB, ISO 640/800/1000, exposure 1/50–1/33 s. No editing software tag. |
| Capture time | 2026-01-02 16:38 → 2026-01-05 16:08, **4 daily sessions** (114 / 203 / 82 / 26 leaves). ID order follows capture order (Spearman 0.97). Each session spans nearly the full SPAD range (min ≤ 13.6, max ≥ 68.8). |
| **Capture style (visual)** | Free-hand top-down photo of one detached leaf on light grey/white paper, with soft shadows. **Not contact imaging.** This answers Phase 1 open item #3. |

Files: `image_audit.csv` (per-image), `image_summary.json`, `exif_summary.csv`, `duplicates_and_filesize.png`, `spad_vs_capture_time.png`.

### 2.2 Duplicate / leakage check
| Method | Result |
|---|---|
| **SHA-256 (exact)** | **0 duplicates** |
| **Whole-image pHash** (64-bit DCT, min over 8 rotations/flips) | **Rejected as a grouping signal.** Every photo is a centred oval leaf on white paper, so pairwise distances cluster tightly (mean 19.9 / 64). 817 pairs fell at ≤10. Visual check showed clearly different leaves at distance 2–4 (e.g. a green cof_285 vs a yellow, speckled cof_95). Kept only as evidence (`phash_*` files). |
| **Leaf-only SIFT + RANSAC** (content-based, the method used) | SIFT restricted to the eroded leaf mask, Lowe ratio 0.75, **one-to-one matches**, RANSAC similarity transform, scale constrained to 0.5–2×. Exhaustive over all **90,100 pairs**. |
| Positive control | 20 seeded leaves were synthetically "re-photographed" (rotation 90–180°, 0.85× scale, brightness change, JPEG re-encode): **30–409 inliers (median 100)**. |
| Real pairs | 99.9th percentile = **4 inliers**. One outlier: **cof_271 ↔ cof_291 = 42 inliers** (near-identity transform: scale 0.99, rotation −1.2°, 30 px shift). |
| Threshold | ≥ 25 inliers → **1 flagged pair, 1 group of size 2** |

**cof_271/cof_291:** photographed 7 minutes apart in the same session, with different SPAD readings (means 59.22 and 60.54). **I cannot confirm whether this is the same physical leaf.** It is grouped conservatively, so both are always in the same split (both are in train). Evidence image: `near_duplicate_candidate_cof_271_cof_291.jpg`. **Please inspect it.**

**Bug found and fixed during this step:** the first SIFT run reported 2,330 "duplicate" pairs with up to 273 inliers. On inspection, the RANSAC transforms were degenerate (scale ≈ 0), because many query keypoints matched the same target keypoint. Enforcing one-to-one matches and a plausible scale range removed them. A regression test pins this (`test_degenerate_collapse_pair_rejected`).

Files: `near_duplicate_groups.csv` (used by the splitter), `near_duplicate_summary.json`, `near_duplicate_positive_control.csv`, `near_duplicate_sift_pairs_top50.csv`, `near_duplicates_sift.png`.

### 2.3 SPAD distribution (`spad_summary.csv`, `spad_distribution.png`)
| | min | q05 | q25 | median | mean | q75 | q95 | max | std |
|---|---|---|---|---|---|---|---|---|---|
| `spad_mean_computed` | 6.26 | 13.62 | 27.98 | 50.22 | 43.77 | 57.54 | 65.52 | 69.92 | 17.53 |
| `spad_reading_std` (within-leaf) | 0.36 | 0.79 | 1.45 | 2.40 | 3.22 | 3.74 | 9.04 | 18.15 | 2.71 |

- The distribution is **left-skewed / bimodal-leaning**: a dense mass at 50–65 and a long tail down to 6.
- **No outliers in `spad_mean_computed`** (Tukey fences).
- **Within-leaf variability (`spad_outliers.csv`):** 38 leaves have `spad_reading_std` above the Tukey fence (> 7.19). 49 leaves have at least one single reading more than 10 SPAD from that leaf's median, e.g. cof_25 has one reading of 79.0 against a median of 51.2, and cof_362 one of 60.4 against 20.1. In total, **50 distinct leaves** are flagged. These are **flagged only, not removed or altered.** They are plausibly real (heterogeneous necrotic leaves, where the meter clip hit different tissue), but could also be entry errors.
- 0 leaves share an identical 5-reading tuple.

### 2.4 Raw health label (`health_label_raw_summary.csv`, `spad_within_leaf_and_raw_label.png`)
The meaning of the codes remains **UNVERIFIED**. These are counts and statistics by raw code only:

| raw code | n | SPAD mean | SPAD median | SPAD min | SPAD max | mean within-leaf std |
|---|---|---|---|---|---|---|
| `0` | 172 | 26.16 | 22.62 | 6.26 | 69.70 | 4.65 |
| `1` | 253 | 55.74 | 55.94 | 38.92 | 69.92 | 2.25 |

The two codes differ strongly in SPAD distribution. No semantic mapping is inferred from this.

---

## 3. Step 3: Leakage-free split

Code: `src/leaf_health/data/splits.py`. Script: `scripts/phase2_04_splits.py`.

- **Unit of assignment:** `dup_group` from §2.2. There are 424 groups: 423 singletons and {cof_271, cof_291}.
- **Stratification:** 10 equal-frequency bins of group-mean SPAD. Each bin is shuffled with `numpy.default_rng(20261124)`. Counts are apportioned 70/15/15 by largest remainder against cumulative targets.
  - **Bug found and fixed:** the first version compared each split against its global total, which biased leftovers to train (304/61/60). It is now fixed.
- **Manifest:** `data/processed/coffee_splits.csv` with columns `id, dup_group, split, spad_bin, spad_mean_computed, spad_reading_std, health_label_raw, locked`.
- **Lock:** `data/processed/coffee_splits.meta.json` records the seed, settings, policy and manifest SHA-256.
  - `load_split_manifest()` refuses a manifest whose hash changed.
  - **`get_split_ids("test")` raises `TestSetLockedError`** unless `allow_test=True` is passed. That is reserved for the final evaluation.
  - The `locked` column is `True` exactly for test rows.
- **Determinism:** rerunning from the source data reproduces the manifest **byte-for-byte**. This is tested.

| split | leaves | % | SPAD min | q25 | median | q75 | max | KS p vs train | raw 0 / raw 1 |
|---|---|---|---|---|---|---|---|---|---|
| train | 298 | 70.1 | 8.60 | 28.04 | 50.31 | 57.60 | 69.92 | – | 121 / 177 |
| val | 64 | 15.1 | 7.14 | 28.47 | 49.90 | 57.18 | 69.34 | 0.998 | 29 / 35 |
| test (🔒) | 63 | 14.8 | 6.26 | 26.70 | 50.16 | 57.61 | 67.68 | 0.999 | 22 / 41 |

Every SPAD decile contributes 6–7 leaves to val and to test (`split_counts_per_spad_bin.csv`). Plots: `split_spad_distribution.png`. The raw-label balance was **not** a stratification target, and it differs somewhat across splits (test has 35% code 0 vs 41% in train).

---

## 4. Step 4: Preprocessing and segmentation

Code: `src/leaf_health/preprocessing/{io.py, segmentation.py}`. Script: `scripts/phase2_02_segmentation_qc.py`.

**I/O conventions (`io.py`):**
- RGB uint8 output, with EXIF orientation applied.
- `np.fromfile` + `cv2.imdecode`, which is safe with spaces in paths.
- Working resolution is a **1024 px longest side** (4000×3000 → 1024×768, `INTER_AREA`).

**Algorithm**, designed from what the audit showed (light, low-chroma paper; leaves green → yellow → brown/necrotic):
1. LAB **chroma** C\* = √(a\*² + b\*²), Gaussian blur, then an **Otsu threshold** (floor 12). Hue is not used, so yellow and brown leaves are kept.
2. **Darkness cue: L < 90** (8-bit) is also treated as foreground. This was added after QC showed dark-brown/purple necrotic tissue at the leaf margin being cut out (cof_134, cof_366, cof_402). That tissue has low chroma (≈10–20) but is far darker than paper or shadows (L ≈ 20–90 vs ≥ ≈120).
   - Measured effect on all 425 masks: pixels are only ever **added** (0 removed). The median gain is +0.24% of the mask, and the top cases were visually confirmed to be necrotic tissue.
3. Opening 5 px, closing 15 px, keep the largest connected component, then fill interior holes. Notches open to the border stay excluded.
4. Flags: tiny (<10%), near-full-frame (>90%), fragmented, low solidity (<0.85), low chroma margin (<5), coverage robust-z > 3.5.

**Segmentation quality (all 425, `segmentation_qc.csv`, `segmentation_summary.json`, `segmentation_metrics.png`):**

| Metric | Result |
|---|---|
| Coverage (fraction of frame) | min 0.262 · p1 0.321 · median 0.449 · p99 0.621 · max 0.641 |
| Tiny (<10%) / near-full-frame (>90%) masks | **0 / 0** |
| Largest component share | min 0.991 (masks are one coherent region) |
| Solidity | min 0.873 · p1 0.933 · median 0.983 |
| Hole-fill fraction | max 4.2% |
| Chroma margin (leaf p5 − background p95) | median 28.5 |
| Leaf touches image border | 0 sides: 15 · 1 side: 76 · 2 sides: 334 (leaf tips often reach the frame edge) |
| Working-res vs full-res mask IoU (10 seeded leaves) | **min 0.9959** |
| Flagged | **1** (cof_366, `low_chroma_margin`). Expected: its included necrotic tissue is near-neutral. Visually correct. |

**Visual verification sheets** (`reports/phase2_audit/`), each row showing original | binary mask | overlay:
- `seg_sheet_random.jpg`: 12 random leaves (seed 20261124)
- `seg_sheet_lowest_coverage.jpg` / `seg_sheet_highest_coverage.jpg`: 8 edge cases each
- `seg_sheet_lowest_solidity.jpg`: 8 most irregular masks. These are genuinely torn or bitten leaves (cof_90, cof_81).
- `seg_sheet_flagged.jpg`: flagged leaves

Masks are cached at `data/interim/masks/<id>.png` (a regenerable cache).

---

## 5. Step 5: Feature extraction

Code: `src/leaf_health/features/{color.py, texture.py, pipeline.py}`. Script: `scripts/phase2_05_features.py`.

- **`scikit-image` 0.26.0** was installed in `.venv` (it pulled in imageio 2.38.2, lazy-loader 0.6 and tifffile 2026.11.16). `requirements.txt` (`scikit-image>=0.25`) and `requirements-lock.txt` were updated.
- **Pixels used:** segmented leaf mask **eroded by 3 px**, which drops leaf/paper blended edge pixels and contact shadow. Background never enters any statistic.
- **Colour (67 features), leaf pixels only:**
  - `rgb_R/G/B`, `hsv_S/V` and `lab_L/a/b`, each with mean, std, median, p10, p25, p75, p90 and IQR.
  - `hsv_H` is circular, so it gets circular mean, circular std and resultant length.
  - All features are prefixed by colour space.
- **GLCM texture (36 features):**
  - Grayscale is fixed-quantised to 32 levels (`gray*32//256`, stored as 1–32). Background is coded 0, and **row/column 0 are dropped** from the GLCM, so only leaf–leaf pixel pairs count.
  - Symmetric matrices at distances **1, 2, 4 px** (at 1024×768) and angles **0°, 45°, 90°, 135°**.
  - Properties: `contrast, dissimilarity, homogeneity, energy, correlation, ASM`, each summarised as **mean and range over the 4 angles**.
  - Naming: `glcm_<prop>_d<dist>_<mean|range>`.
- **No vegetation indices, greenness scores, SPAD or labels** in the feature file.
- **Output:** `data/processed/coffee_features.csv` has **425 rows × (id, split + 103 features)**. Settings and the column list are in `coffee_features.meta.json`, with per-feature stats in `reports/phase2_audit/feature_summary.csv`.
- **Checks:** **0 NaN, 0 Inf, 0 constant columns.** Reruns are **byte-identical**.

---

## 6. Files added / modified

**Modified:**
- `.gitignore`
- `configs/paths.toml`
- `src/leaf_health/config.py` (relative paths now anchored at the project root)
- `requirements.txt`, `requirements-lock.txt`
- `tests/test_config.py`, `tests/test_dataset_access.py`
- `data/DATASET_INVENTORY.md`

**Added: source**
- `src/leaf_health/data/hashing.py`, `near_duplicates.py`, `splits.py`
- `src/leaf_health/preprocessing/__init__.py`, `io.py`, `segmentation.py`
- `src/leaf_health/features/__init__.py`, `color.py`, `texture.py`, `pipeline.py`

**Added: scripts** (run in this order)
- `scripts/_bootstrap.py`
- `phase2_01_audit.py`
- `phase2_02_segmentation_qc.py`
- `phase2_03_near_duplicates.py`
- `phase2_04_splits.py`
- `phase2_05_features.py`

**Added: tests**
- `tests/conftest.py` (synthetic leaf-on-paper fixture with ground-truth mask)
- `test_phase2_data_copy.py`, `test_splits.py`, `test_segmentation.py`, `test_features.py`, `test_near_duplicates.py`

**Added: outputs**
- `data/processed/coffee_splits.csv` + `.meta.json`
- `data/processed/coffee_features.csv` + `.meta.json`
- `data/interim/masks/` (425 PNGs, 3 MB)
- `reports/phase2_audit/` (CSV/JSON summaries, plots, contact sheets; 3.2 MB)

---

## 7. Tests

```bash
.venv/bin/python -m pytest                # everything
.venv/bin/python -m pytest -m "not dataset"   # no external data needed
.venv/bin/python -m pytest -m dataset         # needs the image data
```

| Run | Result |
|---|---|
| Full suite | **94 passed, 0 failed, 0 skipped, 0 warnings** (≈4 s) |
| `-m "not dataset"` | 67 passed |
| `-m dataset` | 27 passed |

**Phase 1 tests:** all still pass. 43 tests now, including the updated config tests.

**Phase 2 test coverage:**

| Area | What is tested |
|---|---|
| `DATA copy` config and integrity | Exact layout (xlsx, Images/, Images.zip; 425 jpgs). Loader reads from the copy. Copy == original. Git-ignored. Relative path is CWD-independent. Trailing-space path still tested via `coffee_original`. |
| Splits | **Zero id overlap** across train/val/test. Union = all 425. Duplicate groups never straddle (cof_271/291 together). 70/15/15 within 1%. Every SPAD decile within ±1.5 of expected per split. KS p > 0.5, medians within 3 SPAD, full range covered. Manifest values == source records. **Test split raises without `allow_test=True`.** Hash lock. **Byte-identical regeneration.** Synthetic unit tests: determinism, seed sensitivity, row-order independence, group integrity. |
| Segmentation | Valid boolean mask and correct bbox. **Deterministic.** IoU > 0.97 vs ground truth. **Grey shadow excluded.** Necrotic margin recovered by the darkness cue (mutation-checked: the test fails with the cue disabled). Green/yellow/brown leaves. Blank paper gives an empty mask. Real images deterministic and equal to the cached masks. All 425 QC metrics in range. |
| Features | 103 named features, none of them greenness proxies. **Deterministic.** **Finite.** **Exact background-pixel invariance** (random-noise and black backgrounds give identical features). Known values (uniform leaf: std = 0, contrast = 0, homogeneity = energy = 1; exact mean/median/IQR). Circular hue across the 0/180 wrap. Texture responds to texture. Empty mask raises. Feature table: 425 rows, splits match the manifest, no label columns, no NaN/Inf/constant columns, recomputation of 3 real leaves matches the CSV. |
| Near-duplicates | Synthetic re-photo detected (≥ 25 inliers). Different leaves not flagged. The degenerate-collapse pair stays rejected. pHash rotation invariance. |

---

## 8. Data-use notes for Phase 3 (not acted on)
- **Test split.** I did look at test-split SPAD distributions to verify balance (§3). Test rows are also included in the descriptive `feature_summary.csv` and in the NaN/Inf checks. Nothing was fitted.
  - In Phase 3, all scaling, feature selection, outlier rules and hyperparameters must be fit on **train only** (with val for tuning).
- **Regression target choice is still open.** Options are `spad_mean_computed` (the source's own average), the per-leaf median of 5 (robust to the 49 single-reading deviations), or sample weighting by `spad_reading_std`. This is a decision for you before Phase 3.
- **Feature resolution.** Features are computed at 1024×768. GLCM distances in px refer to that resolution, so any inference-time image must go through the same `load_working_rgb` path.

## 9. Unresolved issues / edge cases
1. ⚠️ **cof_271 / cof_291**: possibly the same physical leaf. Unconfirmed, and grouped conservatively. Please inspect `near_duplicate_candidate_cof_271_cof_291.jpg`.
2. ⚠️ **50 leaves with inconsistent SPAD readings**: flagged, not altered. How to handle them is a Phase 3 decision.
3. ⚠️ **Segmentation residuals** (all visually reviewed, none is a gross failure):
   - Pale grey dead tissue (neither chromatic nor dark) can still be excluded at the margin, e.g. a small patch on the left of cof_402.
   - On some leaves a thin dark contact-shadow line under a curled rim is included. The 3 px feature erosion mitigates this.
   - Leaf petioles are mostly removed by the opening.
4. ⚠️ **Path discrepancy**: the data lives at `src/leaf_health/DATA copy`, not `src/DATA COPY`. Additional full copies exist (`Images.zip` inside it, and `~/Desktop/DATA copy.zip`).
5. ⚠️ **Domain limits:**
   - All images come from one phone, one paper background and 4 days. That is good for SPAD learning, but **generalisation to field photos or other backgrounds is unproven**.
   - The segmenter assumes a single detached leaf on light neutral paper, so it will not work as-is on in-field images.
6. ⚠️ **Still open from Phase 1:** the health-label meaning (0/1), licences for all datasets, the source paper, and the SPAD meter model.
7. ℹ️ The project is still not under git, so `.gitignore` rules are prepared but not yet exercised.

## 10. Honest completion assessment
**Phase 2 is complete as scoped.**
- Every requested step was executed on all 425 leaves, with saved, reproducible outputs.
- The duplicate check and the split were verified rather than assumed.
- Segmentation quality was measured across the full set and visually inspected on random, extreme and flagged cases.
- Features are finite, deterministic and provably background-invariant.
- 94/94 tests pass.

The caveats above are real but don't block Phase 2. Two of them need **your decision** before Phase 3:
1. The cof_271/291 question.
2. How to treat noisy SPAD readings and which regression target to use.

The test split is locked and has not been used for any fitting.

**Stopping here. Phase 3 will not start until you review and approve.**
