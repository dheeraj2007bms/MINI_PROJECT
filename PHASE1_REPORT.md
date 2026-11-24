# Phase 1 Report: Environment Setup & Verification

**Project:** AI-Based Leaf Health Analysis System
**Date:** 2026-11-24
**Status:** ✅ **PHASE 1 COMPLETE.** The environment is installed and verified, and all 38 tests pass. Open data-verification items are listed in §8. Phase 2 has **not** been started.

No models were trained, no predictions were generated, no datasets were downloaded, and no original dataset files were modified.

---

## 1. Inspection findings (pre-setup)

- `~/Documents/leaf_health_system` was empty. You confirmed it is a **fresh project**.
- The default `python3` was 3.15.2, and Python 3.13 was not installed.
- No virtual environment, dependency file, code or tests existed.
- No ML libraries were installed in any interpreter.
- Datasets exist outside the project (Desktop, Downloads). See §6.

## 2. Environment details

| Property | Value |
|---|---|
| OS / arch | macOS 27.2.1 (26B131), arm64 (Apple Silicon) |
| Project interpreter | **Python 3.13.18** (Homebrew `python@3.13`) in `.venv/` |
| System default `python3` | **3.15.2, unchanged** |
| Other Pythons (untouched) | 3.14.4 (Homebrew), 3.9.6 (`/usr/bin`) |
| pip (venv) | 26.3 |
| Compute | CPU (verified). MPS available: `True` (optional, unused). CUDA: `False` |
| `.venv` size | 1.2 GB |
| Free disk | ~28 GiB after install |

### Actions taken
1. `brew install python@3.13` installed 3.13.18 alongside the existing Pythons. The default was not changed.
2. `/opt/homebrew/bin/python3.13 -m venv .venv`, then upgraded pip inside the venv.
3. `pip install -r requirements.txt` in the venv. Exact resolved versions were frozen to `requirements-lock.txt`.

## 3. Installed dependencies (verified imports)

| Package | Version | Purpose |
|---|---|---|
| torch | 2.15.0 | Deep learning (default macOS arm64 wheel: CPU + MPS) |
| torchvision | 0.29.2 | Image models / transforms |
| opencv-python-headless | 5.1.0.95 | Detection, cropping, segmentation, colour spaces |
| numpy | 2.5.5 | Arrays |
| pandas | 3.1.1 | Tabular labels |
| openpyxl | 3.1.5 | `.xlsx` reader for pandas |
| scikit-learn | 1.9.1 | Classical ML, metrics, CV |
| matplotlib | 3.11.2 | Plots (Agg/headless verified) |
| pytest | 9.2.0 | Test runner |
| *(transitive)* pillow 13.0.0, scipy 1.18.1, sympy 1.14.0, … | see `requirements-lock.txt` | |

Notes:
- `requirements.txt` holds the approved direct dependencies with lower-bound pins. `requirements-lock.txt` is the exact reproducible set.
- The config uses **TOML** read by the standard-library `tomllib`, so PyYAML was not added. Scikit-image and timm were **not** installed because they were outside the approved list. Add them when needed (e.g. GLCM/LBP texture features).

## 4. Project structure

```
leaf_health_system/
├── .gitignore                    excludes .venv, data contents, model weights
├── .venv/                        Python 3.13.18 virtual environment
├── PHASE1_REPORT.md
├── pyproject.toml                project metadata + pytest config (pythonpath=src, "dataset" marker)
├── requirements.txt              approved direct dependencies
├── requirements-lock.txt         exact installed versions
├── configs/
│   └── paths.toml                dataset paths (trailing-space safe), label/licence status flags
├── data/
│   ├── DATASET_INVENTORY.md      source, licence status, labels, approved/blocked uses
│   ├── raw/README.md             intentionally empty; datasets read in place
│   ├── interim/                  (empty)
│   └── processed/                (empty)
├── notebooks/                    (empty)
├── reports/                      (empty)
├── src/leaf_health/
│   ├── __init__.py
│   ├── config.py                 loads paths.toml; expands "~"; never strips whitespace; env-var overrides
│   └── data/
│       ├── __init__.py
│       └── coffee.py             loads coffee SPAD records + image pairing with strict integrity checks
└── tests/
    ├── test_environment.py       interpreter, venv, imports, CPU torch/OpenCV/matplotlib
    ├── test_config.py            config loading, trailing space, status flags, overrides
    ├── test_dataset_access.py    external dataset files exist and are readable
    └── test_coffee_dataset.py    425-image ↔ Excel matching, 5 SPAD readings + average
```

### Trailing-space handling
`configs/paths.toml` stores `root = "~/Desktop/Mini project /DATA"`. The TOML quoted string keeps the trailing space. `config.py` only applies `expanduser` and never `.strip()`. `test_config.py` asserts that the path component is exactly `"Mini project "`. Any dataset root can be overridden with `LEAF_DATASET_<NAME>_ROOT`.

### Coffee loader behaviour (`src/leaf_health/data/coffee.py`)
- Reads `coffee.xlsx` and requires the columns `id, SPAD_1..5, SPAD_Avg, Healthy/Unhealthy`.
- Rejects duplicate ids, missing or non-numeric SPAD values, `SPAD_Avg` differing from the mean of the 5 readings by more than 0.05, records without images, and images without records.
- Output per leaf: `id, image_path, SPAD_1..5, spad_avg_recorded, spad_mean_computed, spad_reading_std, health_label_raw`.
- The health label stays **raw (0/1)**. No `healthy` column is created. `attrs` carry `health_label_mapping="UNVERIFIED"` and `licence="PENDING_VERIFICATION"`.

## 5. Test results

Command: `.venv/bin/python -m pytest`

```
platform darwin -- Python 3.13.18, pytest-9.2.0, pluggy-1.7.0
collected 38 items
tests/test_coffee_dataset.py ............     (12)
tests/test_config.py .....                    (5)
tests/test_dataset_access.py ......           (6)
tests/test_environment.py ...............     (15)
============================= 38 passed =============================
```

| Subset | Result |
|---|---|
| All tests | **38 passed**, 0 failed, 0 skipped |
| `-m "not dataset"` (code/env only, no external data) | 25 passed |
| `-m dataset` (needs external datasets) | 13 passed |

What the tests verify:

| Requirement | Tests | Result |
|---|---|---|
| Dependency imports | 9 imports + Python 3.13 + venv + CPU torch matmul + ResNet18 forward pass (random init, no download, no training) + OpenCV HSV + matplotlib Agg | ✅ |
| Dataset accessibility | coffee dir/images/xlsx, 425 JPGs, **all 425 image headers verified**, full OpenCV decode of a sample, maize files, wheat folder | ✅ |
| 425 coffee images ↔ Excel records | 1:1 match, each record maps to its own filename, ids exactly `cof_1…cof_425`, unique paths | ✅ |
| Five SPAD readings + average | 425×5 finite numeric values, `SPAD_Avg` = mean of 5 (±0.05), all values within 0–100 | ✅ |
| Health label unverified | raw values ⊆ {0,1}, flagged `UNVERIFIED`, no semantic column invented | ✅ |
| Loader rejects bad data | synthetic fixtures (in a temp `Mini project ` folder): wrong average, missing reading, record without image, image without record | ✅ |

**Dataset preservation check:** 0 files modified in any of the three original dataset folders during this session (`find -newermt`). `coffee.xlsx` still has its timestamp of 10 Nov 16:26.

## 6. Datasets (details in `data/DATASET_INVENTORY.md`)

| Dataset | Location | Labels | Licence | Approved uses |
|---|---|---|---|---|
| Coffee images + SPAD | `~/Desktop/Mini project /DATA` | 5 SPAD readings + avg (✅ verified), health 0/1 (⚠️ mapping unverified) | ⚠️ pending | **Image→SPAD regression**, feature extraction |
| Maize spectral + SPAD | `~/Downloads/MLSdataset …` | SPAD (3 readings + mean), stage, cultivar, N level | ⚠️ pending | Spectral reference only. **Not for image models.** |
| Winter wheat images | `~/Downloads/Winter Wheat …` | ❌ none | ⚠️ pending | None until annotated |

## 7. Issues resolved in Phase 1

| Issue | Resolution |
|---|---|
| No Python 3.13 | Installed via Homebrew. Default 3.15 untouched. |
| No virtual environment | `.venv` (3.13.18) created |
| No dependency manifest | `requirements.txt` + `requirements-lock.txt` |
| No ML libraries | Installed and import-verified |
| No project structure / tests | Created (§4), 38 tests passing |
| Trailing-space folder path | Handled in config and loader, covered by tests |
| Scattered datasets, no provenance record | Referenced in place via config. Inventory created. |

## 8. Unresolved issues (carry into Phase 2 planning)

1. ⚠️ **Coffee health label mapping is UNVERIFIED** (0 vs 1). Health classification on this label is blocked until it is confirmed from the source.
2. ⚠️ **Licences pending** for all three datasets. Coffee source paper attribution is also unconfirmed.
3. ⚠️ **Coffee capture protocol is unknown** (contact vs free-hand imaging, SPAD meter model). This affects how well an image→SPAD model will generalise to ordinary leaf photos.
4. ⚠️ **Single-species SPAD data.** Only coffee has paired image→SPAD labels.
5. ❌ **No labelled data** for leaf detection/cropping, segmentation, real-leaf validation, multi-species identification, or nutrient deficiency/severity.
6. ℹ️ **Duplicate data on disk:** `Images.zip` (775 MB) duplicates `Images/`, and the maize dataset is duplicated under `DATA_2`. Left untouched as instructed. You can remove them manually if you want the space back.
7. ℹ️ **Disk headroom ~28 GiB.** Keep large intermediates out of the project or clean them regularly.
8. ℹ️ **Maize record-level integrity is not yet tested.** Only file accessibility was tested, since maize is not used by any image model.
9. ℹ️ The project is not under git. Running `git init` is recommended before Phase 2 (not done without approval).

## 9. Phase 1 completion status

| Task | Status |
|---|---|
| Install Python 3.13 (default unchanged) | ✅ |
| Project `.venv` (3.13) | ✅ |
| `requirements.txt` | ✅ |
| Install deps + verify imports | ✅ |
| Project structure (src, tests, configs, data, notebooks, reports) | ✅ |
| Datasets kept in place | ✅ (verified unmodified) |
| Config with dataset paths (trailing space handled) | ✅ |
| Dataset inventory | ✅ |
| Tests: imports, access, 425-image matching, SPAD readings/average | ✅ 38/38 passed |
| Health mapping marked unverified | ✅ |
| Licences marked pending | ✅ |
| **Phase 1** | ✅ **COMPLETE.** Awaiting your go-ahead for Phase 2. |

### How to reproduce
```bash
cd ~/Documents/leaf_health_system
source .venv/bin/activate          # Python 3.13.18
python -m pytest                   # all tests
python -m pytest -m "not dataset"  # without external datasets
```
