# Grounded Remedy Lookup Module — Report

Branch `phase3-spad`. Status: **complete, awaiting review.** Not wired into the pipeline or Streamlit app.

## 0. Phase 5 commit

Phase 5 was already committed when this task started. Nothing new was committed for Step 0.

| Item | Value |
|---|---|
| Commit | `9bc90c1` — `Phase 5 complete: end-to-end report pipeline and Streamlit web UI (174 tests)` |
| Files | `PHASE5_REPORT.md`, `app/streamlit_app.py`, `requirements.txt`, `requirements-lock.txt`, `src/leaf_health/pipeline/{__init__,report,visuals}.py`, `tests/test_phase5_pipeline.py` (8 files, +1033 lines) |
| Large data / weights committed | none (`.gitignore` excludes data, `*.joblib`, `*.safetensors`, `*.bin`, …) |
| `git status` before this task | clean |

The remedy work is **uncommitted**: `src/leaf_health/remedies/`, `tests/test_phase5_remedies.py` and this report.

## 1. Module structure

```
src/leaf_health/remedies/
├── __init__.py          lazy re-exports only (stdlib only; no torch / transformers / data access)
├── knowledge_base.json  static, human-curated, versioned (schema 1.0, kb_version 2026-11-25)
└── lookup.py            deterministic lookup + CLI
```

API: `get_remedy(diagnosis, confidence=None, min_confidence=0.0) -> dict`, `normalize_diagnosis`, `load_knowledge_base`, `SUPPORTED_DISEASES`, `STATUS_*`.

CLI:
```
PYTHONPATH=src .venv/bin/python -m leaf_health.remedies.lookup --diagnosis rust [--confidence 0.9 --min-confidence 0.5]
```

The CLI prints JSON. An out-of-range confidence is a usage error and exits with code 2.

### Decision order (first rule that applies wins)

| Condition | `status` | `remedy_available` | `remedy` |
|---|---|---|---|
| `None`, `""`, whitespace (or a bool) | `NO_VERIFIED_DISEASE_DIAGNOSIS` | False | None |
| `confidence < min_confidence` | `LOW_CONFIDENCE_DIAGNOSIS` | False | None |
| normalises to `healthy` | `HEALTHY_NO_REMEDY_NEEDED` | False | None; a `healthy_info` routine-scouting note is attached |
| anything not a KB key or alias (`"0"`, `"1"`, `"nitrogen_deficiency"`, SPAD numbers, free text) | `UNVERIFIED_OR_UNSUPPORTED_DIAGNOSIS` | False | None |
| `rust` / `leaf_miner` / `phoma` / `cercospora`, or one of their aliases | `MATCHED_VERIFIED_DISEASE` | True | full KB entry |

- **Normalisation:** lowercase, strip, then collapse spaces and hyphens to `_`. Every result matches only exact aliases: no fuzzy or substring matching, so `"rusty"` and `"rust disease"` are refused.
- **Confidence:** must be a number in [0, 1]; anything else raises `ValueError`.
- **Output fields:** every result carries `safety_disclaimer`, `method` (`deterministic_knowledge_base_lookup (no generative model)`) and `kb_version`.
- **Copies:** returned payloads are deep copies, so a caller cannot change the cached KB.
- **Load-time checks:** when the KB is loaded, the module checks that all 5 entries exist, that required fields are non-empty, and that every reference has a citation plus a DOI or URL. It also rejects an alias that maps to two diseases.

## 2. Supported conditions (Arabica coffee leaves)

| ID | Name | Causal agent | References |
|---|---|---|---|
| `rust` | Coffee leaf rust | *Hemileia vastatrix* (fungus, Pucciniales) | Talhinhas et al. 2017 *Mol. Plant Pathol.* doi:10.1111/mpp.12512; Avelino et al. 2015 *Food Security* doi:10.1007/s12571-015-0446-9; Pacific Pests fact sheet 141; Hawaii Dept. Agriculture NPA 20-03 |
| `leaf_miner` | Coffee leaf miner | *Leucoptera coffeella* (insect pest, Lepidoptera) | Dantas et al. 2021 *Insects* doi:10.3390/insects12121130; Esgario et al. 2020 doi:10.1016/j.compag.2019.105162 |
| `phoma` | Phoma leaf spot | *Phoma* spp. (*P. tarda* / *Boeremia coffeae*) | Silva et al. 2025 *Acta Sci. Agron.* 47 e71454; Q-bank/EPPO *Boeremia coffeae* (ASCOCF); Esgario et al. 2020 |
| `cercospora` | Brown eye spot | *Cercospora coffeicola* | Pacific Pests fact sheet 142; Souza et al. 2015 *Plant Pathol.* doi:10.1111/ppa.12250; Vale et al. 2021 *Eur. J. Plant Pathol.* doi:10.1007/s10658-020-02170-y |
| `healthy` | informational only | — | Esgario et al. 2020 (class taxonomy) |

Each disease entry has these fields:
- `disease_id`, `canonical_name`, `aliases` and `causal_agent_type`;
- `cultural_and_sanitation_steps`, `scouting_and_monitoring_notes` and `general_management_classes`;
- `source_references`, each with citation, doi, url and `supports`;
- `safety_disclaimer`.

The class set (healthy / leaf miner / rust / phoma / cercospora) follows Esgario et al. 2020.

### How the citations were checked (limitation)

On 2026-11-25 a bibliographic web search confirmed each reference's existence, title and DOI or URL. Where I could not confirm a co-author, I cut it to "et al.". References I could not confirm by title were left out, for example Lorenzetti 2015 and a REAN 2024 Phoma paper.

**The full texts were not reviewed line by line.** The guidance text is a conservative general summary of integrated management, not a prescription, and the KB says so in `citation_verification.limitation`. Before any farmer-facing use, an agronomist should review the KB.

## 3. Anti-fabrication rules (enforced by code and tests)

- **No generation:** there is no LLM or text generator. `lookup.py` and `__init__.py` import only the standard library, and an AST test enforces the allowed import set.
- **No other inputs:** the module never reads SPAD values, `health_label_raw`, splits, features or models. A subprocess test confirms that after import plus a lookup, none of the following are loaded:
  - `torch`, `transformers`, `sklearn`, `cv2`, `numpy`, `pandas` or `streamlit`;
  - `leaf_health.{models,data,pipeline,validation}`.
- **Refusal by default:**
  - The unverified coffee labels `0`/`1`, in both int and string form, return `UNVERIFIED_OR_UNSUPPORTED_DIAGNOSIS`.
  - So do nutrient terms, SPAD-like strings and other crops' diseases.
  - No alias in the KB collides with `0`, `1`, `nitrogen_deficiency`, `unhealthy` or `diseased`.
- **No doses:**
  - The KB contains no rates or doses; a regex test checks for patterns like `ml/ha` or `kg/ha`.
  - Every chemical management class names local registration and labels.
- **Safety disclaimer:** every entry, and every lookup result, carries one saying that a local extension service or agronomist must verify the guidance and that regional product labels and regulations must be followed. It also says an image diagnosis must be confirmed in the field.
- **No diagnosis source yet:** this module turns a verified diagnosis into guidance; it does not diagnose. The project has no verified disease classifier yet, so the Phase 5 report still lists `remedy_recommendation` as `NOT_ENABLED_PENDING_VERIFIED_DATA`, and a test asserts this.

## 4. Guardrails respected

- **Frozen files unchanged:** `models/`, the splits and features CSVs, `src/leaf_health/{models,preprocessing,validation,pipeline}`, `scripts/phase*`, all existing `tests/test_*.py` and `app/streamlit_app.py`.
  - `git diff 9bc90c1` is empty for all of them, and a test runs the same check.
  - SHA-256 pins also cover the pipeline and app (new), and the validation code, model, split and features (same pins as Phase 5).
- **Test split stays locked:** `allow_test` never appears in the remedy code, and an AST test plus a text test check this.
- **Nothing installed, nothing downloaded.**

## 5. Test results

```
.venv/bin/python -m pytest      →  257 passed in 35.55 s  (0 skipped, 0 failed)
  existing:  174 passed (unmodified, incl. all SHA-256 hash locks and AST test-unlock checks)
  new:        83 passed  tests/test_phase5_remedies.py
```

What the new tests cover:
- **Matches:** 19 alias and case variants across the 4 diseases.
- **Matched entries:** complete fields, references (DOI format, https URLs) and disclaimer wording.
- **No doses in the guidance:** a regex check, plus a check that chemical classes defer to local rules.
- **Threshold edge case:** a confidence exactly equal to the minimum is accepted.
- **Missing diagnosis:** `None`, `""` and whitespace.
- **Healthy:** variants such as `Healthy` and `HEALTHY` return no remedy.
- **Unverified or unsupported:** 28 cases (`0`, `1`, nutrient terms, SPAD values, near-misses, other crops).
- **Low confidence:** all keys, including `healthy` and nonsense.
- **Input validation:** invalid confidence values raise `ValueError`.
- **Knowledge base:** the exact status-code set, KB structure and unique aliases, deep-copy safety and determinism.
- **Isolation:** import and lookup are stdlib-only, the CLI works, the module is not wired into the pipeline or app, and nothing uses `allow_test`.
- **Frozen artefacts:** hashes and the `git diff` check.
