"""End-to-end leaf analysis report: detect -> validate -> segment (visuals) -> SPAD -> structured report.

    from leaf_health.pipeline.report import analyze_leaf, report_to_json, report_to_markdown
    report = analyze_leaf("leaf.jpg")                        # JSON-serialisable dict
    report, visuals = analyze_leaf_with_visuals("leaf.jpg")  # + in-memory RGB overlays

All model work is delegated to the frozen, verified modules:
  detection + validation + SPAD -> leaf_health.validation.gated_spad.detect_validate_and_predict_spad
                                   (which calls the untouched leaf_health.models.predict.predict_spad)
  segmentation overlay          -> leaf_health.preprocessing.segmentation (Phase 2)
  coffee-leaf stress (Phase 4B)  -> leaf_health.health.predict.predict_health (BRACOL EfficientNet-B0)
  remedy advisory               -> leaf_health.remedies.get_remedy, fed ONLY classifier-detected BRACOL stresses
SPAD is reported as a numeric chlorophyll-meter estimate only. No health, disease, nutrient or remedy output
is derived from SPAD. Stress classification + remedies run only on accepted leaves and only when the BRACOL
checkpoint is present (``health_enabled``); otherwise they stay NOT_ENABLED_PENDING_VERIFIED_DATA. Species,
nutrient deficiency and environmental sensors remain NOT_ENABLED_PENDING_VERIFIED_DATA.

CLI:  PYTHONPATH=src .venv/bin/python -m leaf_health.pipeline.report <image> [--crop] [--device mps]
                                       [--no-health] [--out-md report.md] [--out-json report.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from leaf_health.pipeline import NOT_ENABLED
from leaf_health.validation import UNVERIFIED

REPORT_VERSION = "5.0"
HEALTH_REPORT_VERSION = "5.1"   # report with Phase 4B stress classification + grounded remedies
SPAD_MODEL = "svr_rbf"
# Phase 3B one-time locked test evaluation (reports/phase3_spad/test_metrics_svr_rbf.json; checked by tests)
LOCKED_TEST_BENCHMARK = {"mae": 4.56, "rmse": 5.97, "r2": 0.885, "n": 63,
                         "mae_ci95": [3.65, 5.55], "source": "Phase 3B locked test (63 coffee leaves, evaluated once)"}
LOW_SPAD_ADVISORY_BELOW = 20.0
HIGH_SPAD_ADVISORY_ABOVE = 58.0
PHASE3B_BAND_BIAS = {"below_20": 4.95, "above_60": -3.72}  # mean (pred - true) on the locked test, by measured SPAD band

UNENABLED_MODULES = {
    "species_identification": {"status": NOT_ENABLED,
                               "reason": "No verified multi-species leaf dataset is available; the system is built on coffee leaves only."},
    "health_classification": {"status": NOT_ENABLED,
                              "reason": "The coffee dataset's 0/1 health column has UNVERIFIED meaning; no verified health/disease labels exist."},
    "nutrient_deficiency": {"status": NOT_ENABLED,
                            "reason": "No verified nutrient labels or validated SPAD thresholds; SPAD is not converted into deficiency verdicts."},
    "remedy_recommendation": {"status": NOT_ENABLED,
                              "reason": "Requires verified diagnoses, none of which are enabled; no agronomic advice is generated."},
    "environmental_sensors": {"status": NOT_ENABLED,
                              "reason": "Temperature and humidity sensors are planned future additions; no sensor data is integrated."},
}

SCIENTIFIC_CAVEATS = [
    "Single species: SPAD model trained and tested on coffee leaves only.",
    "Capture domain: one detached leaf, top-down, on light neutral paper, indoor light, one phone (realme 9).",
    f"SPAD accuracy: locked-test MAE {LOCKED_TEST_BENCHMARK['mae']} SPAD (95% CI 3.65-5.55), R² {LOCKED_TEST_BENCHMARK['r2']}, n=63.",
    "Estimates regress toward the mean: very low SPAD tends to be over-estimated, very high SPAD under-estimated.",
    "SPAD is a relative chlorophyll-meter reading; no health or nutrient verdict is derived from it.",
    f"Rejection of physical plastic/silk leaves: {UNVERIFIED}.",
    f"Leaf detection in cluttered / outdoor backgrounds: {UNVERIFIED}.",
    "Validator false-reject rate on real in-domain leaves ≈ 1-2% (1/64 val leaves rejected as 'fake').",
]

PIPELINE_COVERAGE = [
    {"module": "Leaf detection (Grounding DINO tiny)", "status": "ACTIVE_VERIFIED_IN_DOMAIN",
     "evidence": "Phase 4A val: 64/64 detected, box IoU 0.985 vs segmentation bbox (leaf on paper only)."},
    {"module": "Real-leaf validation (SigLIP base)", "status": "ACTIVE_PARTIALLY_VERIFIED",
     "evidence": f"Phase 4A val: 98.4% real-leaf acceptance; 4/4 synthetic negatives rejected; fake-leaf rejection {UNVERIFIED}."},
    {"module": "Leaf segmentation (Phase 2 LAB/Otsu)", "status": "ACTIVE_VERIFIED_IN_DOMAIN",
     "evidence": "Phase 2 automated QC + visual review on all 425 coffee images (1 flagged, visually correct); "
                 "assumes a single leaf on light paper; used unchanged by the SPAD model."},
    {"module": "SPAD estimation (svr_rbf)", "status": "ACTIVE_VERIFIED",
     "evidence": "Phase 3B locked test: MAE 4.56, RMSE 5.97, R² 0.885 (n=63)."},
    *[{"module": k.replace("_", " ").capitalize(), "status": v["status"], "evidence": v["reason"]} for k, v in UNENABLED_MODULES.items()],
]

HEALTH_MODULE_KEYS = ("health_classification", "remedy_recommendation")
HEALTH_CAVEATS = [
    "Coffee-leaf stress classifier: BRACOL-trained (Arabica, leaf on light paper); classes Cercospora, leaf miner, "
    "Phoma, rust only. Other disorders/crops are out of scope.",
    "'no_annotated_symptom' is not a verified 'healthy' verdict; no remedy is looked up for it.",
    "Remedy text is a static, citation-backed knowledge-base entry (not generated); verify with local extension "
    "services and product labels before acting.",
]


def _health_coverage(bench: dict | None) -> list[dict]:
    t = (bench or {}).get("test")
    ev = (f"BRACOL locked test (one-time, n={t['n']}): macro-F1 {t['macro_f1']:.3f}, weighted-F1 {t['weighted_f1']:.3f}, "
          f"macro balanced accuracy {t['macro_balanced_accuracy']:.3f}." if t else
          "BRACOL validation only (locked test not yet evaluated).")
    return [{"module": "Coffee-leaf stress classification (BRACOL EfficientNet-B0)", "status": "ACTIVE_VERIFIED_IN_DOMAIN",
             "evidence": ev + " Arabica coffee leaves on light paper only."},
            {"module": "Remedy recommendation (grounded lookup)", "status": "ACTIVE_VERIFIED",
             "evidence": "Deterministic, citation-backed knowledge base (leaf_health.remedies); runs only for "
                         "classifier-detected BRACOL stresses; never from SPAD."}]


def remedy_advisory(health: dict) -> dict:
    """get_remedy() for every classifier-detected stress (or a single NO_VERIFIED_DISEASE_DIAGNOSIS result)."""
    from leaf_health.remedies import get_remedy
    detected = health.get("detected_stresses") or []
    results = [get_remedy(d["remedy_key"], confidence=d["probability"], min_confidence=d["threshold"]) for d in detected]
    if not results:
        results = [get_remedy(None)]
    return {"diagnosis_source": health["model_id"], "input_diagnoses": [d["remedy_key"] for d in detected],
            "any_remedy_available": any(r["remedy_available"] for r in results), "results": results}


_REJECTION_TEXT = {
    "REJECT_FAKE_LEAF": "Classified as an artificial/fake leaf (real-vs-fake margin below the calibrated threshold).",
    "REJECT_DRAWING": "Classified as a drawing, illustration or printed picture of a leaf.",
    "REJECT_NON_LEAF": "Classified as not a plant leaf.",
}


def _native(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def spad_advisories(spad: float | None, qc: dict, out_of_domain_crop: bool) -> list[str]:
    """Plain-language advisories about the reliability of a SPAD estimate (never a health verdict)."""
    if spad is None:
        return []
    adv = []
    if spad < LOW_SPAD_ADVISORY_BELOW:
        adv.append(f"Extremity advisory: predicted SPAD < {LOW_SPAD_ADVISORY_BELOW:g}. On the locked test, leaves measured below 20 "
                   f"were over-estimated by {PHASE3B_BAND_BIAS['below_20']:+.2f} SPAD on average (regression toward the mean); "
                   "the true value may be lower.")
    if spad > HIGH_SPAD_ADVISORY_ABOVE:
        adv.append(f"Extremity advisory: predicted SPAD > {HIGH_SPAD_ADVISORY_ABOVE:g}. On the locked test, leaves measured above 60 "
                   f"were under-estimated by {abs(PHASE3B_BAND_BIAS['above_60']):.2f} SPAD on average (regression toward the mean); "
                   "the true value may be higher.")
    if qc.get("prediction_outside_train_target_range"):
        adv.append("QC: prediction lies outside the SPAD range seen in training (8.6-69.9).")
    if qc.get("n_features_out_of_train_range"):
        adv.append(f"QC: {qc['n_features_out_of_train_range']} image feature(s) outside the training range "
                   "(possible different camera, lighting or background).")
    if qc.get("segmentation_flags"):
        adv.append(f"QC: segmentation flags {qc['segmentation_flags']}.")
    if out_of_domain_crop:
        adv.append("Out-of-domain: SPAD was computed on a detector crop, not a whole photo of a detached leaf on light paper; "
                   "accuracy on such inputs is unverified.")
    return adv


def _detection_section(det: dict) -> dict:
    keys = ("leaf_detected", "num_detections", "primary_box", "primary_score", "box_area_fraction",
            "image_size", "prompt", "thresholds", "model_id", "device")
    return {k: det.get(k) for k in keys}


def _validation_section(val: dict | None) -> dict | None:
    if val is None:
        return None
    keys = ("decision", "is_valid_leaf", "real_leaf_score", "fake_leaf_score", "drawing_score", "non_leaf_score",
            "real_vs_fake_margin", "stage1_winner", "all_prompt_scores", "thresholds", "model_id", "device")
    return {k: val.get(k) for k in keys}


def build_report(gate: dict, input_filename: str, *, timestamp_utc: str | None = None,
                 health: dict | None = None, health_enabled: bool = False, health_benchmark: dict | None = None) -> dict:
    """Pure report construction from a gated_spad result (testable without any model).

    ``health_enabled=False`` (default) gives the Phase 5 report unchanged. With ``health_enabled=True`` the
    report gains ``health_classification`` + ``remedy_advisory`` (None unless the leaf was accepted and a
    ``health`` result from predict_health is supplied)."""
    det, val, spad_res = gate["detection"], gate["validation"], gate["spad_result"]
    accepted, stage = bool(gate["accepted"]), gate["rejection_stage"]
    reason = None
    if stage == "detection":
        reason = f"No leaf detected (no box with score ≥ {det['thresholds']['box_threshold']})."
    elif stage == "validation":
        reason = _REJECTION_TEXT.get(val["decision"], val["decision"])

    spad_section = None
    if accepted and spad_res is not None:
        qc = spad_res.get("qc", {})
        spad = spad_res.get("spad")
        if spad is None:  # gate passed, but the frozen SPAD pipeline's own QC blocked the estimate
            accepted, stage = False, "spad_qc"
            reason = qc.get("reason", "SPAD pipeline quality control failed.")
        spad_section = {
            "spad": spad,
            "unit": "SPAD units (estimate of the mean of 5 SPAD-meter readings per leaf)",
            "model": SPAD_MODEL if spad_res.get("model") == SPAD_MODEL else spad_res.get("model"),
            "ok": bool(spad_res.get("ok")),
            "expected_error": f"typical absolute error ≈ ±{LOCKED_TEST_BENCHMARK['mae']} SPAD (locked-test MAE)",
            "locked_test_benchmark": LOCKED_TEST_BENCHMARK,
            "qc": qc,
            "out_of_domain_crop_warning": bool(gate.get("out_of_domain_crop_warning")),
            "advisories": spad_advisories(spad, qc, bool(gate.get("out_of_domain_crop_warning"))),
            "interpretation_note": "Numeric chlorophyll-meter estimate only. No health, disease or nutrient verdict is "
                                   "derived from SPAD (no verified thresholds).",
        }
    report = {
        "report_version": REPORT_VERSION,
        "timestamp_utc": timestamp_utc or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_filename": input_filename,
        "accepted": accepted,
        "rejection_stage": stage,
        "rejection_reason": reason,
        "detection": _detection_section(det),
        "validation": _validation_section(val),
        "spad_estimation": spad_section,
        "unenabled_modules": UNENABLED_MODULES,
        "pipeline_coverage": PIPELINE_COVERAGE,
        "scientific_caveats": SCIENTIFIC_CAVEATS,
    }
    if health_enabled:
        hc = None
        if accepted and health is not None:
            hc = dict(health)
            if health_benchmark is not None:
                hc["benchmark"] = health_benchmark
        report["report_version"] = HEALTH_REPORT_VERSION
        report["health_classification"] = hc
        report["remedy_advisory"] = remedy_advisory(health) if hc is not None else None
        report["unenabled_modules"] = {k: v for k, v in UNENABLED_MODULES.items() if k not in HEALTH_MODULE_KEYS}
        report["pipeline_coverage"] = [c for c in PIPELINE_COVERAGE
                                       if c["module"] not in {k.replace("_", " ").capitalize() for k in HEALTH_MODULE_KEYS}]
        report["pipeline_coverage"][4:4] = _health_coverage(health_benchmark)
        report["scientific_caveats"] = [*SCIENTIFIC_CAVEATS, *HEALTH_CAVEATS]
    return report


def analyze_leaf_with_visuals(image_path, use_detector_crop: bool = False, device: str = "cpu",
                              input_filename: str | None = None, use_health: bool = True) -> tuple[dict, dict]:
    """Run the full pipeline; returns (report, visuals). visuals holds in-memory RGB uint8 arrays.
    Stress classification runs on the same image the SPAD model saw (full photo, or detector crop)."""
    from leaf_health.health import predict as health_predict
    from leaf_health.pipeline import visuals as vis
    from leaf_health.validation import leaf_detector
    from leaf_health.validation.gated_spad import detect_validate_and_predict_spad

    image_path = Path(image_path)
    gate = detect_validate_and_predict_spad(image_path, use_detector_crop, device=device)
    rgb = leaf_detector.as_rgb(image_path)
    det = gate["detection"]
    health_enabled = bool(use_health and health_predict.is_available())
    health = bench = None
    if health_enabled and gate["accepted"]:
        src = leaf_detector.crop_detected_leaf(rgb, det["primary_box"]) if use_detector_crop else rgb
        health = health_predict.predict_health(src, device=device)
        health["input_source"] = "detector crop" if use_detector_crop else "full image"
        bench = health_predict.benchmark()
    report = build_report(gate, input_filename or image_path.name, health=health,
                          health_enabled=health_enabled, health_benchmark=bench)

    visuals = {"input": rgb,
               "detection_overlay": vis.detection_overlay(rgb, det["primary_box"], det["primary_score"]),
               "segmentation_overlay": None, "segmentation_overlay_source": None}
    if gate["accepted"]:
        if use_detector_crop:
            seg_src = leaf_detector.crop_detected_leaf(rgb, det["primary_box"])
            visuals["segmentation_overlay_source"] = "detector crop (what the SPAD model saw)"
        else:
            seg_src = rgb
            visuals["segmentation_overlay_source"] = "full image (what the SPAD model saw)"
        visuals["segmentation_overlay"], seg_info = vis.segmentation_overlay(seg_src)
        report["segmentation"] = seg_info
    else:
        report["segmentation"] = None
    return report, visuals


def analyze_leaf(image_path, use_detector_crop: bool = False, device: str = "cpu",
                 input_filename: str | None = None, use_health: bool = True) -> dict:
    return analyze_leaf_with_visuals(image_path, use_detector_crop, device, input_filename, use_health)[0]


def report_to_json(report: dict) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False, default=_native)


def _fmt(v, nd=3):
    return "—" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def _health_markdown(r: dict) -> list[str]:
    h, ra = r.get("health_classification"), r.get("remedy_advisory")
    L = ["## Coffee leaf stress classification (BRACOL)", ""]
    if h is None:
        return L + ["Not run (input rejected).", "", "## Remedy & management advisory", "", "Not run (input rejected).", ""]
    L += [f"**{h['predicted_class'].replace('_', ' ')}** — confidence {h['confidence']:.3f} "
          f"({h['confidence_definition']}) · model `{h['model_id']}` · input: {h.get('input_source', '—')}", "",
          "| Class | Probability | Threshold | Detected |", "|---|---|---|---|"]
    det = {d["class"] for d in h["detected_stresses"]}
    L += [f"| {k} | {p:.3f} | {h['thresholds'][k]:.2f} | {'yes' if k in det else 'no'} |" for k, p in h["probabilities"].items()]
    t = (h.get("benchmark") or {}).get("test")
    if t:
        L += ["", f"Locked BRACOL test (n={t['n']}): macro-F1 {t['macro_f1']:.3f}, weighted-F1 {t['weighted_f1']:.3f}, "
                  f"macro balanced accuracy {t['macro_balanced_accuracy']:.3f}."]
    L += [""] + [f"- {c}" for c in h["caveats"]] + ["", "## Remedy & management advisory", ""]
    for res in ra["results"]:
        if not res["remedy_available"]:
            L += [f"- `{res['status']}` — {res['message']}"]
            continue
        rem = res["remedy"]
        L += [f"### {rem['canonical_name']} (`{res['matched_disease']}`, p={res['confidence']:.3f})", "",
              f"*Causal agent:* {rem['causal_agent_type']}", "", "**Cultural & sanitation steps**", ""]
        L += [f"- {x}" for x in rem["cultural_and_sanitation_steps"]]
        L += ["", "**Scouting & monitoring**", ""] + [f"- {x}" for x in rem["scouting_and_monitoring_notes"]]
        L += ["", "**General management classes**", ""] + [f"- {x}" for x in rem["general_management_classes"]]
        L += ["", "**Sources**", ""] + [f"- {s['citation']} " + (f"doi:{s['doi']}" if s["doi"] else s["url"])
                                         for s in res["source_references"]]
        L += [""]
    L += ["", f"> ⚠️ {ra['results'][0]['safety_disclaimer']}", ""]
    return L


def report_to_markdown(report: dict) -> str:
    r = report
    L = [f"# Leaf Analysis Report", "",
         f"- **Input:** `{r['input_filename']}`",
         f"- **Generated (UTC):** {r['timestamp_utc']} · report v{r['report_version']}",
         f"- **Result:** {'✅ ACCEPTED' if r['accepted'] else '❌ REJECTED'}"
         + ("" if r["accepted"] else f" at stage `{r['rejection_stage']}` — {r['rejection_reason']}"), ""]
    s = r.get("spad_estimation")
    L += ["## SPAD chlorophyll estimate", ""]
    if s is None or s.get("spad") is None:
        L += ["Not computed (input rejected before or during SPAD estimation).", ""]
    else:
        b = s["locked_test_benchmark"]
        L += [f"**{s['spad']:.1f} SPAD** — {s['expected_error']}", "",
              f"- Model: `{s['model']}` · locked test MAE {b['mae']}, RMSE {b['rmse']}, R² {b['r2']} (n={b['n']})",
              f"- QC: ok={s['ok']}, out-of-domain crop warning={s['out_of_domain_crop_warning']}",
              f"- {s['interpretation_note']}"]
        L += [f"- ⚠️ {a}" for a in s["advisories"]]
        L += [""]
    if "health_classification" in r:
        L += _health_markdown(r)
    d = r["detection"]
    L += ["## Detection (Grounding DINO)", "",
          "| Field | Value |", "|---|---|",
          f"| Leaf detected | {d['leaf_detected']} |", f"| Primary score | {_fmt(d['primary_score'])} |",
          f"| Primary box [x1,y1,x2,y2] | {d['primary_box']} |", f"| Box area fraction | {_fmt(d['box_area_fraction'])} |",
          f"| Model | `{d['model_id']}` |", ""]
    v = r.get("validation")
    L += ["## Validation (SigLIP)", ""]
    if v is None:
        L += ["Not run (no leaf detected).", ""]
    else:
        L += [f"- Decision: **{v['decision']}** · real−fake margin {_fmt(v['real_vs_fake_margin'])} "
              f"(threshold {v['thresholds']['fake_margin_threshold']})", "",
              "| Category | Prompt | Softmax | Logit |", "|---|---|---|---|"]
        L += [f"| {p['category']} | {p['prompt']} | {p['softmax']:.3f} | {p['logit']:.2f} |" for p in v["all_prompt_scores"]]
        L += ["", f"Model: `{v['model_id']}`", ""]
    L += ["## Pipeline coverage", "", "| Module | Status | Evidence / reason |", "|---|---|---|"]
    L += [f"| {c['module']} | `{c['status']}` | {c['evidence']} |" for c in r["pipeline_coverage"]]
    L += ["", "## Scientific caveats", ""] + [f"- {c}" for c in r["scientific_caveats"]] + [""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="End-to-end leaf analysis report")
    ap.add_argument("image")
    ap.add_argument("--crop", action="store_true", help="SPAD on the detector crop (experimental, out-of-domain)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    ap.add_argument("--no-health", action="store_true", help="skip the BRACOL stress classifier + remedies")
    ap.add_argument("--out-md")
    ap.add_argument("--out-json")
    a = ap.parse_args(argv)
    rep = analyze_leaf(a.image, a.crop, a.device, use_health=not a.no_health)
    if a.out_json:
        Path(a.out_json).write_text(report_to_json(rep))
    if a.out_md:
        Path(a.out_md).write_text(report_to_markdown(rep))
    print(report_to_json(rep))


if __name__ == "__main__":
    sys.exit(main())
