# Dataset Inventory

Paths are in `configs/paths.toml`. Originals stay in their original locations and are never modified. Exception (Phase 2): you placed a working copy of the coffee dataset in `src/leaf_health/DATA copy/`. It is git-ignored, treated as read-only, and verified byte-identical to the original.
Rule: each dataset may only be used for the tasks listed under *Approved uses*. Labels are used exactly as recorded by the source, and none are inferred or fabricated.

Status legend: ✅ verified locally · ⚠️ pending verification · ❌ not available

---

## 1. Coffee leaf images + measured SPAD: `coffee`

| Field | Value |
|---|---|
| Location (working copy, used by code) | `src/leaf_health/DATA copy/` (config key `coffee`). Verified SHA-256 identical to the original (all 427 files) on 2026-11-24. Git-ignored. |
| Location (original, provenance) | `~/Desktop/Mini project /DATA/` (config key `coffee_original`; **trailing space in `Mini project `**) |
| Files | `coffee.xlsx` (labels), `Images/` (425 × `cof_N.jpg`, ~775 MB), `Images.zip` (duplicate of `Images/`) |
| Probable source | Linked to the paper *"Smartphone Contact Imaging and 1-D CNN for Leaf Chlorophyll Estimation in Agriculture"* (`agriculture-14-01262-v2.pdf`, same folder). ⚠️ **Not confirmed.** |
| Licence | ⚠️ **PENDING VERIFICATION.** Do not redistribute until confirmed. |
| Species | Coffee (single species) |
| Image type | **Phase 2 audit:** free-hand, top-down photos of single detached leaves on light grey/white paper, with soft shadows. Not contact imaging. All taken with a realme 9 phone (f/1.75, 5.24 mm, flash off, auto WB, ISO 640–1000), 4000×3000 after EXIF orientation. Captured 2026-01-02 → 2026-01-05 over 4 sessions; ID order follows capture time (Spearman 0.97). ⚠️ SPAD meter model still unknown. |
| Labels | `SPAD_1`…`SPAD_5` (5 SPAD meter readings per leaf), `SPAD_Avg` (their mean), `Healthy/Unhealthy` (0/1) |
| Verified locally | ✅ 425 records ↔ 425 images, 1:1 by `id` = filename stem · ✅ ids `cof_1`…`cof_425` · ✅ no missing values · ✅ `SPAD_Avg` = mean of 5 readings (±0.05) · ✅ all SPAD values within 0–100 · ✅ **all 425 images fully decoded** (Phase 2) · ✅ 0 exact duplicate images · ⚠️ 1 possible same-leaf pair (cof_271/cof_291), kept in the same split group · ⚠️ 50 leaves with high within-leaf SPAD spread (see `reports/phase2_audit/spad_outliers.csv`) |
| SPAD summary | `SPAD_Avg` 6.3–69.9, mean 43.8, SD 17.5 |
| Health label | Raw counts: `1` = 253, `0` = 172. ⚠️ **Mapping UNVERIFIED.** It is unknown whether 1 means healthy or unhealthy. The loader exposes it only as `health_label_raw`. |
| **Approved uses** | Image → SPAD regression (core feature). RGB/texture feature extraction on coffee leaves. |
| **Blocked uses** | Health classification, until the 0/1 mapping is verified from the source. Any use as a nutrient-deficiency label. |

## 2. Maize spectral reflectance + SPAD: `maize_spectral`

| Field | Value |
|---|---|
| Location | `~/Downloads/MLSdataset Spectral reflectance and SPAD value of maize leaves/` (canonical) |
| Duplicates | `~/Desktop/Mini project /DATA_2/MLSdataset …` (folder copy(ies) + `.zip`). Left untouched. |
| Source | Published as "MLSdataset". ⚠️ Original publication / DOI not yet recorded. |
| Licence | ⚠️ **PENDING VERIFICATION** |
| Modality | **Point spectrometer reflectance** (`*.mn.txt`, wavelength column from 325 nm). **No photographs.** |
| Labels | SPAD meter readings (3 readings + mean per leaf). Growth stages R1, V6, V8, V12. Cultivars ZD / YK. Nitrogen levels N0 / N2 / N4. |
| Verified locally | ✅ files present and readable · ⚠️ record-level integrity not yet tested |
| **Approved uses** | Spectral–SPAD reference analysis. Literature/validation context for SPAD ranges in maize. |
| **Blocked uses** | **Any image-based model** (no images). Must not be used as image→SPAD training labels. |

## 3. Winter wheat leaf images: `wheat_images`

| Field | Value |
|---|---|
| Location | `~/Downloads/Winter Wheat Leaf Images Dataset/Wheat Dataset/` |
| Contents | 1,081 × `IMG*.jpg` phone photos, ~7.8 GB, one flat folder |
| Source | ⚠️ Unknown / not recorded |
| Licence | ⚠️ **PENDING VERIFICATION** |
| Labels | ❌ **None**: no label file, CSV or class subfolders |
| Verified locally | ✅ folder readable, JPGs present |
| **Approved uses** | None for supervised training. Possible future use for leaf detection/segmentation **only after** annotations are created or obtained and approved. |
| **Blocked uses** | SPAD, health, species or deficiency training (no labels). |

---

## 4. BRACOL Arabica coffee leaf biotic stress: `bracol` (Phase 4B)

| Field | Value |
|---|---|
| Location | `data/raw/bracol/archive (2)/`, placed in the project by the user. Git-ignored (`data/raw/*`), read-only, 349 MB. |
| Provenance | Two Roboflow Universe YOLOv8 exports of the BRACOL leaf photos, described in Esgario, Krohling & Ventura (2020), *Comput. Electron. Agric.* 169:105162, doi:10.1016/j.compag.2019.105162. **REVIEWED:** `BRACOL_REVIEWED_ANNOTATIONS/BRACOL_REVIEWED`, workspace `detection-disease-coffe-leafs`, project `bracol-validado` v3, exported 2024-11-22, 1744 images. **ORIGINAL:** `BRACOL-ORIGINAL-ANNOTATIONS/BRACOL-ORIGINAL-DETECT`, workspace `jonatan-fragoso`, project `bracol-original-detect` v1, exported 2025-03-19, 1141 images. Neither export applied preprocessing or augmentation. |
| Licence | CC BY 4.0, as stated in the Roboflow READMEs. ⚠️ Not independently verified, so the config keeps `licence = "PENDING_VERIFICATION"`. |
| Image type | Single detached Arabica coffee leaf on light paper, landscape. All images are 2048×1024 and all decode with OpenCV. |
| Labels | YOLO lesion **boxes** for 4 classes: `Cercospora`, `Miner`, `Phoma`, `Rust`. There are **no image-level labels**. Image labels are derived as **multi-label** from box presence: 333/1744 REVIEWED images have 2 or more stresses. 272 images have **empty** label files and are recorded as `no_annotated_symptom`. ⚠️ They are **not** verified as healthy. |
| Verified locally | ✅ 1744 REVIEWED images, 1744 unique SHA-256, 0 exact duplicates. ✅ ORIGINAL is a subset of REVIEWED: the same 1141 photos, pixel-identical, but labels differ on 411 of them and Roboflow splits differ on 176, so only REVIEWED is used. ⚠️ 1 near-duplicate pair (ids 758/759, the same leaf photographed twice) is kept in one split group. |
| Split | `data/processed/bracol_splits.csv`, SHA-256-locked in `.meta.json`. 70/15/15 by group, stratified by label combination, seed 20261125: train 1221 / val 262 / test 261. Roboflow's own splits are ignored. **The test split is locked** (`get_bracol_split("test")` raises `TestSetLockedError`). |
| **Approved uses** | Image-level multi-label coffee-leaf stress classification: Cercospora / leaf miner / Phoma / rust. Passing a classifier-detected stress to `leaf_health.remedies.get_remedy`. |
| **Blocked uses** | Treating `no_annotated_symptom` as a verified "healthy" label. SPAD or nutrient work (BRACOL has no SPAD or nutrient data). Mixing the two exports. |

## Gaps (no suitable labelled data available locally)

| Pipeline stage | Status |
|---|---|
| Leaf detection / cropping | ❌ no bounding boxes |
| Leaf segmentation | ❌ no masks |
| Real-leaf validation (leaf vs non-leaf) | ❌ no negative set |
| Species identification | ❌ no multi-species labelled image set |
| Nutrient deficiency + severity | ❌ none |
| Remedies | ❌ needs a curated, cited knowledge base |

## Open verification items

1. Coffee `Healthy/Unhealthy`: does 0 or 1 mean healthy? Confirm from the source paper or data authors.
2. Coffee: confirm source publication, licence and capture protocol (contact vs free-hand, SPAD meter model).
3. Maize: record DOI and licence.
4. Wheat: record source and licence. Confirm that no labels exist upstream.
