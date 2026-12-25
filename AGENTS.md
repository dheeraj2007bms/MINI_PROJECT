# AGENTS.md: instructions for coding agents

Before any work, read `HANDOFF_REPORT.md` in full. Sections 0, 7, 8 and 9 matter most. It is the complete project briefing; the `PHASE*_REPORT.md` files hold the details.

## Environment
- Use the project venv only: `.venv/bin/python` (Python 3.13). Don't use the system Python, and don't install packages without asking.
- Run module CLIs with `PYTHONPATH=src`. Set `HF_HUB_OFFLINE=1`, because the pretrained weights are already cached in `~/.cache/huggingface`.
- Run the tests with `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest`. The full suite takes about 1 minute.

## Rules you must not break
1. **Locked test sets.** Never pass `allow_test=True` (coffee) or `allow_bracol_test=True` (BRACOL) in new code. Never re-run `scripts/phase3b_test_eval.py` or `scripts/phase4b_03_bracol_test_eval.py`. Fit on train only and select on val.
2. **Frozen files are SHA-256 pinned by tests.** These include models, the split CSVs, `coffee_features.csv`, `src/leaf_health/{models,preprocessing,validation,remedies}`, the pipeline and the app. Don't change them unless the task requires it. If you do, update the pin in the same change and state why.
3. **Never fabricate.** Unbuilt features stay `NOT_ENABLED_PENDING_VERIFIED_DATA`. Never use the coffee `Healthy/Unhealthy` 0/1 column. "No annotated symptom" is not "healthy". SPAD never drives a health verdict or a remedy.
4. **Remedies come only from `src/leaf_health/remedies/knowledge_base.json`,** with citations and the safety disclaimer. Never add doses or rates.
5. **Image models use geometry-only augmentation.** No colour jitter.
6. **Never modify or delete the datasets.** This covers `src/leaf_health/DATA copy/`, `data/raw/` and anything under `~/Desktop` or `~/Downloads`.
7. **Never commit data or model binaries.** Don't commit or push without the owner's approval.

## Workflow
- Make small, focused changes. Run the full test suite after each change and report the real results.
- At the end of a phase or task, write a short Markdown report: what changed, test results, limitations and open questions. Then stop for review.
- If a requirement conflicts with these rules or with a test, stop and ask. Don't work around it.
