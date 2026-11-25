# Phase 4A: Zero-Shot Leaf Detector (Grounding DINO) and Real-vs-Fake Validator (SigLIP)

**Date:** 2026-11-25 · **Scope:** an input gate in front of the frozen `svr_rbf` SPAD model, kept strictly separate from it. No species, health or nutrient work was done.

## Summary

| Measure (64 val coffee leaves, CPU) | Result |
|---|---|
| Detection rate (Grounding DINO) | **64 / 64 (100%)**; primary score 0.83–0.95 (median 0.93); exactly one box per image |
| Box IoU vs Phase 2 mask bounding box | **mean 0.985**, min 0.959; 100% of leaves at ≥ 0.90 |
| Real-leaf acceptance (SigLIP gate recall) | **63 / 64 (98.4%)**; 1 false reject (cof_184, labelled "fake") |
| SPAD through the gate vs direct `predict_spad` | **identical** (max \|diff\| = 0.0) |
| Synthetic negatives rejected | **4 / 4**, all at the validation stage. The detector fired on every one. |
| Physical plastic/silk leaf rejection | **UNVERIFIED_PENDING_CUSTOM_SAMPLES** (no fake-leaf photos exist) |
| Cluttered or outdoor background detection | **UNVERIFIED_PENDING_CUSTOM_SAMPLES** (no such photos exist) |
| Tests | **145 passed**: 117 existing, unmodified, plus 28 new |

Main findings:

- **SigLIP, given the four specified prompts and a highest-score rule, calls genuine coffee leaves "fake".** It accepted only 11% of train leaves and 8% of val leaves. Coffee leaves are glossy and waxy.
- **I therefore built a two-stage rule with a threshold calibrated on train real leaves only.** It keeps genuine-leaf recall high (98.4% on val).
- **Its power to reject real plastic leaves has not been measured,** and it is probably weak.
- **Grounding DINO localises leaves very precisely but does not reject non-leaves on its own.**

---

## 1. Frozen Phase 1–3B assets: confirmed unmodified

| Asset | Check | Status |
|---|---|---|
| `models/tabular_svr_rbf.joblib`, `models/spad_candidate.json` | SHA-256 equals the hash recorded in Phase 3B (new test, plus checks before and after the eval script) | unchanged |
| `data/processed/coffee_splits.csv`, `coffee_features.csv` | SHA-256 equals the Phase 3B hash | unchanged |
| `src/leaf_health/models/*.py` (incl. `predict.py`), `src/leaf_health/preprocessing/*.py` | SHA-256 pinned in `tests/test_phase4a_gate.py`; `git diff HEAD` is empty | unchanged |
| `scripts/phase3*`, `tests/test_phase3*` | `git diff HEAD` is empty | unchanged |
| Test split | Phase 4A code contains no `allow_test` at all (new test). Only train leaves were used for calibration and only val leaves for evaluation. | still locked |

Files modified in tracked code: `requirements.txt`, `requirements-lock.txt` and `.gitignore`. Everything else is new: `src/leaf_health/validation/`, `scripts/phase4a_*`, `tests/test_phase4a_gate.py` and `reports/phase4_validation/`.

## 2. Dependencies, model downloads and disk

| Item | Value |
|---|---|
| Installed into `.venv` | `transformers` 5.24.1, `sentencepiece` 0.2.3, `protobuf` 7.36.2 |
| Transitive additions (no existing package changed version) | `huggingface_hub` 2.4.0, `tokenizers` 0.23.3, `safetensors` 0.8.0, `hf-xet`, `httpx2`, `pydantic`, `PyYAML`, `regex`, `tqdm`, `rich`, `typer`, and others; full list in `requirements-lock.txt` |
| `IDEA-Research/grounding-dino-tiny` | 172 M parameters; `model.safetensors` 689 MB |
| `google/siglip-base-patch16-224` | 203 M parameters; `model.safetensors` 813 MB |
| Hugging Face cache (`~/.cache/huggingface`, outside the repo) | 1.4 GB |
| Free disk space | **27 GiB before → 25 GiB after** (the venv grew to 1.4 GB; the HF cache adds 1.4 GB) |
| Git | `.gitignore` now also excludes `*.safetensors`, `*.bin` and `*.gguf`. `git ls-files` lists no weight files. |

## 3. Components

### `src/leaf_health/validation/leaf_detector.py`

- **Model and loading:** Grounding DINO tiny with prompt `"a plant leaf."`, `box_threshold` 0.35 and `text_threshold` 0.25 (the IDEA reference defaults). The model loads lazily, is cached per device, uses CPU by default and accepts an optional `device="mps"`.
- **Input:** a path is loaded with the same EXIF-aware, 1024 px loader the SPAD pipeline uses. Boxes are in the pixel coordinates of that working image, which is reported as `image_size`.
- **Output:** `detect_leaf()` returns `leaf_detected`, `num_detections`, `primary_box` (highest score, ties broken by larger area), `primary_score`, `box_area_fraction`, `all_detections`, `model_id` and `thresholds`, plus `image_size`, `prompt` and `device`.
- **Cropping:** `crop_detected_leaf(rgb, box, pad_fraction=0.08)` handles reversed corners, out-of-image coordinates and non-finite or empty boxes, which raise `ValueError`.
- **CLI:** `PYTHONPATH=src .venv/bin/python -m leaf_health.validation.leaf_detector <image> [--device mps]`

### `src/leaf_health/validation/leaf_validator.py`

- **Model and prompts:** SigLIP base, with the four prompts exactly as specified (real / fake / drawing / non-leaf).
- **Scores:** the `*_score` fields are a softmax over the four SigLIP logits. `all_prompt_scores` also gives each prompt's raw logit and SigLIP's own per-prompt sigmoid.
- **Decision rule.** This is a change from plain argmax, made because argmax fails on real leaves (section 4).
  1. **Leaf photo vs drawing vs non-leaf:** `logsumexp(real, fake)` is compared with the drawing and non-leaf logits. A loss here gives `REJECT_DRAWING` or `REJECT_NON_LEAF`.
  2. **Real vs fake:** `real_vs_fake_margin = logit_real − logit_fake`. If it is below `fake_margin_threshold = −4.3966`, the result is `REJECT_FAKE_LEAF`; otherwise `ACCEPT_REAL_LEAF`.
- **Threshold calibration:** one-class, using `scripts/phase4a_calibrate_validator.py` on all **298 train** leaves through the deployed detector-crop path. The threshold is the 1st percentile of the margin, which rejects 1.0% of train leaves (3 of 298).
- **CLI:** `PYTHONPATH=src .venv/bin/python -m leaf_health.validation.leaf_validator <image> [--fake-margin-threshold X] [--device mps]`

### `src/leaf_health/validation/gated_spad.py`

`detect_validate_and_predict_spad(image_path, use_detector_crop=False)`:

- **Step A:** detection. If nothing is found, it returns `accepted: False, rejection_stage: "detection"`.
- **Step B:** SigLIP runs on the padded detector crop. If the crop fails, it returns `rejection_stage: "validation"`.
- **Step C:** the untouched `leaf_health.models.predict.predict_spad` is called on the original image path, so the result is bit-identical to the Phase 3B path. With `use_detector_crop=True`, the crop is written to a temporary lossless PNG, passed to `predict_spad`, and the result is flagged `out_of_domain_crop_warning: True`.
- **Every result** carries `caveats` stating that fake-leaf rejection and cluttered-background detection are `UNVERIFIED_PENDING_CUSTOM_SAMPLES`, and describing the SPAD model's domain.
- **CLI:** `PYTHONPATH=src .venv/bin/python -m leaf_health.validation.gated_spad <image> [--crop] [--device mps]`

Importing any of the three modules does not import `transformers` or download anything; a test checks this.

## 4. Why the validator is not a plain argmax

| SigLIP decision with the 4 specified prompts | Train (n=298) | Val (n=64) |
|---|---|---|
| Plain argmax = "real leaf" (accept rate) | 11.1% | **7.8%** (59 of 64 val leaves argmax to "fake") |
| Median softmax, val: real / fake / drawing / non-leaf | – | 0.16 / **0.78** / 0.0005 / 0.06 |
| Two-stage rule, stage 1 = leaf photo | 298 / 298 | 64 / 64 |
| Two-stage rule, accept | 98.99% (calibrated) | **98.4%** |

- **The calibration makes no assumption about what a fake leaf looks like.** It only limits false rejects of genuine leaves, because the dataset contains no fake leaves.
- **Consequences:**
  - (a) A plastic leaf whose margin falls inside the range of real coffee leaves (−4.8 to +1.7 on train) will be **accepted**. Many probably will be, since SigLIP already rates genuine coffee leaves as plastic-looking.
  - (b) The margin decreases as SPAD rises (Spearman ρ = −0.43 on train and −0.32 on val), so dark, glossy, healthy leaves are the ones most at risk of false rejection.
- **I also tried ensembles of several prompts per category** on 60 train leaves while designing the rule. They did not make real and fake separable (argmax acceptance about 57%), and they labelled the synthetics less sensibly, so I kept the specified prompts.

## 5. Results on the 64 val coffee leaves

Files: `reports/phase4_validation/val_gate_results.csv` (per leaf), `gate_eval_summary.json`, `val_gate_distributions.png` and `val_gate_contact_sheet.jpg`. The contact sheet shows the rejected leaf, the 3 lowest-margin leaves, the 3 lowest-IoU leaves and 8 random leaves, with the detector box in yellow and the Phase 2 mask box in teal.

| Metric | Value |
|---|---|
| Detection rate | 100% (64/64), one box each |
| Primary score | mean 0.916, median 0.925, min 0.831 (threshold 0.35) |
| Primary box / image area | median 0.62 |
| IoU vs Phase 2 mask bbox | mean 0.985, median 0.987, min 0.959; ≥ 0.90 for 64/64 |
| Validator stage 1 | leaf photo for 64/64 (no drawing or non-leaf decisions) |
| Real-leaf acceptance (recall) | **98.4% (63/64)** |
| False-reject rate | **1.6% (1/64)** |
| Rejected leaf | cof_184, a normal, intact, healthy-looking green leaf (SPAD 42.3), margin −5.55, `REJECT_FAKE_LEAF` |
| Real − fake margin | min −5.55, median −1.50, max +1.97 |
| SPAD parity, gated vs direct `predict_spad` | 0.0 for all 63 accepted leaves |
| CPU time per image (detector + validator + SPAD) | median 2.3 s |

**On the IoU:** it is near-perfect because these are single leaves on plain paper, where any sensible box equals the mask's bounding box. It confirms the detector localises correctly on in-domain photos. It says nothing about cluttered scenes.

**On cof_184:** it is a clear real leaf with nothing unusual visible. This is the cost of a threshold placed where it is: about 1% of real leaves will be rejected as "fake".

## 6. Synthetic negatives

Files: `synthetic_negatives_results.csv`, `synthetic_negatives_sheet.jpg`, and the 4 PNG inputs in `synthetic_negatives/`.

| Image | Detector fired? (score) | Rejected at | Decision |
|---|---|---|---|
| Blank paper | yes (0.51, whole frame) | validation | REJECT_NON_LEAF |
| Gaussian noise | yes (0.80, whole frame) | validation | REJECT_NON_LEAF |
| Solid green rectangle | yes (0.89) | validation | REJECT_NON_LEAF |
| Line-drawn leaf sketch | yes (0.91) | validation | REJECT_NON_LEAF |

- **All 4 were rejected, and SPAD was never computed for any of them.**
- **The detector returned "a plant leaf" boxes for every one,** so it is not a rejection mechanism. All rejection came from SigLIP.
- **The sketch was rejected as non-leaf, not as a drawing.** The `REJECT_DRAWING` branch has not fired on any input yet, and its behaviour on real printed or drawn leaves is unverified.
- **These are easy cases** and say little about realistic spoofs.

## 7. Caveats: what is NOT established

| Claim | Status |
|---|---|
| Rejects physical plastic or silk leaves | **UNVERIFIED_PENDING_CUSTOM_SAMPLES**. No fake-leaf photos were available; the threshold was calibrated on real leaves only, and SigLIP already rates real coffee leaves as plastic-like. |
| Rejects printed photos or screen images of leaves | **UNVERIFIED_PENDING_CUSTOM_SAMPLES** |
| Detects leaves in cluttered, outdoor or on-plant scenes | **UNVERIFIED_PENDING_CUSTOM_SAMPLES**. Val IoU is on plain paper only. |
| SPAD on detector crops from other scenes | **Out of domain.** The output carries `out_of_domain_crop_warning: True`, and the SPAD model was trained only on whole photos of detached leaves on light paper. |
| Generalises to other species | Untested (coffee only) |
| Calibrated false-reject rate (~1–2%) | Holds for this dataset's capture setup only |

### Running your own benchmarks (no code changes needed)

Put each kind of photo in its own folder (jpg/png/bmp/tif/webp) and run:

```
HF_HUB_OFFLINE=1 .venv/bin/python scripts/phase4a_eval_gate.py --skip-val \
    --fake-dir      ~/photos/plastic_leaves  \
    --non-leaf-dir  ~/photos/objects         \
    --cluttered-dir ~/photos/leaves_in_field \
    --real-dir      ~/photos/real_leaves
```

- **Outputs** go to `reports/phase4_validation/custom/`: `custom_<kind>_results.csv`, `custom_<kind>_sheet.jpg` and `custom_benchmark_summary.json`, which gives the accept and correct rates against the expected outcome.
- **Expected outcomes:** real → ACCEPT, cluttered → ACCEPT (SPAD run on the detector crop, flagged out of domain), fake → REJECT, non-leaf → REJECT.
- **Omitting `--skip-val`** also reruns the val evaluation.
- **Single images:**
  - `PYTHONPATH=src .venv/bin/python -m leaf_health.validation.gated_spad <image> [--crop]`
  - the `leaf_detector` and `leaf_validator` CLIs (section 3).

If fake leaves turn out to be accepted, the threshold could be recalibrated as a two-class problem. That needs a held-out set of fake-leaf photos; tuning on the same photos used to report results would be leakage.

## 8. Tests

Commands:

```
.venv/bin/python scripts/phase4a_calibrate_validator.py   # 298 train leaves, ~12 min CPU
.venv/bin/python scripts/phase4a_eval_gate.py             # 64 val leaves + synthetics, ~3.5 min CPU
.venv/bin/python -m pytest
```

Result: **145 passed, 0 failed** (16.5 s). That is the 117 Phase 1–3B tests, unmodified, plus 28 new tests in `tests/test_phase4a_gate.py`:

| Group | Tests |
|---|---|
| Frozen assets | Prediction and preprocessing source SHA-256 pinned; Phase 3B model, candidate, split and feature hashes unchanged; the gate delegates to the frozen `predict_spad`; Phase 4A code contains no `allow_test`; importing the modules does not load `transformers` |
| Crop clamping | Padding maths; border clamping; reversed and outside-image coordinates; 5 invalid-box cases; negative padding |
| Detector logic (mocked) | Threshold filtering; highest-score primary; tie-break by area; clipping; no-detection result; prompt normalisation; device guard |
| Validator logic (mocked logits) | Accept; fake decided by margin, not argmax; drawing; non-leaf; logsumexp pooling; invalid logits; `UNVERIFIED` flag present |
| Gated wrapper (mocked) | Blocks at detection (validator and SPAD not called); blocks at validation (validator receives the crop; SPAD not called); accept passes the original path to the frozen predictor; crop mode sets `out_of_domain_crop_warning` and cleans up its temp file |
| Integration (real weights; skipped if the HF cache is absent) | Train leaf cof_1 is detected and accepted, and its SPAD is identical to direct `predict_spad`; blank paper is rejected, with identical results on two runs |

## 9. Assessment

**Ready:**
- the components and wrapper;
- precise detection on in-domain photos;
- non-destructive gating that leaves SPAD output exactly as it was;
- rejection of trivial non-leaf inputs.

**Not established:**
- rejection of physical fakes, printed or drawn leaves, and leaves in clutter.

Of these, the real-vs-fake decision is the weakest part. With SigLIP-base zero-shot it is close to a one-class "looks like our real leaves" check. A plastic leaf that looks like a coffee leaf will probably pass. That claim should only be made after measuring it with the custom-benchmark command above.

**Stopping here** and waiting for your review before any further Phase 4 work. Nothing has been committed. Phase 4A changes are uncommitted on branch `phase3-spad`.
