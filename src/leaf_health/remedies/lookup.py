"""Deterministic, citation-backed remedy lookup for verified coffee-leaf disease diagnoses.

    PYTHONPATH=src .venv/bin/python -m leaf_health.remedies.lookup --diagnosis rust [--confidence 0.9 --min-confidence 0.5]

Rules (anti-fabrication):
* Pure dictionary lookup in ``knowledge_base.json``; no generative model, no free text produced here.
* ``None`` / blank -> NO_VERIFIED_DISEASE_DIAGNOSIS; confidence below ``min_confidence`` ->
  LOW_CONFIDENCE_DIAGNOSIS; healthy -> HEALTHY_NO_REMEDY_NEEDED; anything else not in the KB
  (``"0"``, ``"1"``, ``"nitrogen_deficiency"``, SPAD values, free text) -> UNVERIFIED_OR_UNSUPPORTED_DIAGNOSIS.
  In all of these ``remedy_available`` is False and ``remedy`` is None.
* Only rust / leaf_miner / phoma / cercospora return a remedy, always with source references
  and the safety disclaimer.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
from functools import lru_cache
from pathlib import Path

KB_PATH = Path(__file__).with_name("knowledge_base.json")
SUPPORTED_DISEASES = ("rust", "leaf_miner", "phoma", "cercospora")
HEALTHY = "healthy"

STATUS_NO_DIAGNOSIS = "NO_VERIFIED_DISEASE_DIAGNOSIS"
STATUS_LOW_CONFIDENCE = "LOW_CONFIDENCE_DIAGNOSIS"
STATUS_HEALTHY = "HEALTHY_NO_REMEDY_NEEDED"
STATUS_UNSUPPORTED = "UNVERIFIED_OR_UNSUPPORTED_DIAGNOSIS"
STATUS_MATCHED = "MATCHED_VERIFIED_DISEASE"

DISEASE_FIELDS = ("disease_id", "canonical_name", "aliases", "causal_agent_type", "cultural_and_sanitation_steps",
                  "scouting_and_monitoring_notes", "general_management_classes", "source_references",
                  "safety_disclaimer")
HEALTHY_FIELDS = ("disease_id", "canonical_name", "aliases", "informational_note", "routine_scouting_notes",
                  "source_references", "safety_disclaimer")

STATUS_MESSAGES = {
    STATUS_NO_DIAGNOSIS: "No verified disease diagnosis was provided; no remedy is returned.",
    STATUS_LOW_CONFIDENCE: "Diagnosis confidence is below the required minimum; no remedy is returned.",
    STATUS_HEALTHY: "Leaf diagnosed as healthy; no disease treatment is indicated. Continue routine scouting.",
    STATUS_UNSUPPORTED: ("Diagnosis is not a recognised verified disease key (supported: rust, leaf_miner, phoma, "
                         "cercospora); no remedy is guessed."),
    STATUS_MATCHED: "Matched a verified disease key; static, citation-backed guidance returned.",
}


def _key(text: str) -> str:
    """Lowercase, strip, collapse whitespace / hyphens to single underscores."""
    return re.sub(r"[\s\-]+", "_", text.strip().lower())


def _validate(kb: dict) -> None:
    entries = kb.get("entries", {})
    missing_ids = set(SUPPORTED_DISEASES + (HEALTHY,)) - set(entries)
    if missing_ids:
        raise ValueError(f"knowledge base missing entries: {sorted(missing_ids)}")
    for did, e in entries.items():
        fields = HEALTHY_FIELDS if did == HEALTHY else DISEASE_FIELDS
        if missing := [f for f in fields if not e.get(f)]:
            raise ValueError(f"knowledge base entry {did!r} missing/empty fields: {missing}")
        if e["disease_id"] != did:
            raise ValueError(f"entry key {did!r} != disease_id {e['disease_id']!r}")
        for ref in e["source_references"]:
            if not ref.get("citation") or not (ref.get("doi") or ref.get("url")):
                raise ValueError(f"entry {did!r} has a reference without citation and DOI/URL: {ref}")


@lru_cache(maxsize=1)
def _load_cached() -> tuple[dict, dict[str, str]]:
    kb = json.loads(KB_PATH.read_text(encoding="utf-8"))
    _validate(kb)
    alias_map: dict[str, str] = {}
    for did, e in kb["entries"].items():
        for name in (did, e["canonical_name"], *e["aliases"]):
            k = _key(name)
            if alias_map.get(k, did) != did:
                raise ValueError(f"alias {name!r} maps to both {alias_map[k]!r} and {did!r}")
            alias_map[k] = did
    return kb, alias_map


def load_knowledge_base() -> dict:
    """Validated knowledge base (a deep copy; the cached original cannot be mutated by callers)."""
    return copy.deepcopy(_load_cached()[0])


def normalize_diagnosis(diagnosis) -> str | None:
    """Canonical KB id for a diagnosis string/alias, or None when blank or unrecognised."""
    if diagnosis is None or isinstance(diagnosis, bool):
        return None
    text = str(diagnosis)
    if not text.strip():
        return None
    return _load_cached()[1].get(_key(text))


def _check_confidence(value, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a number in [0, 1] (got {value!r})")
    return float(value)


def get_remedy(diagnosis: str | None, confidence: float | None = None, min_confidence: float = 0.0) -> dict:
    """Deterministic remedy lookup for a verified diagnosis. See module docstring for the rules."""
    confidence = _check_confidence(confidence, "confidence")
    min_confidence = _check_confidence(min_confidence, "min_confidence")
    kb, _ = _load_cached()
    out = {
        "remedy_available": False,
        "status": None,
        "message": None,
        "input_diagnosis": None if diagnosis is None else str(diagnosis),
        "matched_disease": None,
        "confidence": confidence,
        "min_confidence": min_confidence,
        "remedy": None,
        "source_references": [],
        "safety_disclaimer": kb["entries"][HEALTHY]["safety_disclaimer"],
        "method": "deterministic_knowledge_base_lookup (no generative model)",
        "kb_version": kb["kb_version"],
    }

    def done(status: str) -> dict:
        out["status"], out["message"] = status, STATUS_MESSAGES[status]
        return out

    if diagnosis is None or isinstance(diagnosis, bool) or not str(diagnosis).strip():
        return done(STATUS_NO_DIAGNOSIS)
    if confidence is not None and confidence < min_confidence:
        return done(STATUS_LOW_CONFIDENCE)
    did = normalize_diagnosis(diagnosis)
    if did == HEALTHY:
        h = kb["entries"][HEALTHY]
        out["matched_disease"] = HEALTHY
        out["healthy_info"] = {"informational_note": h["informational_note"],
                               "routine_scouting_notes": list(h["routine_scouting_notes"])}
        out["source_references"] = copy.deepcopy(h["source_references"])
        return done(STATUS_HEALTHY)
    if did not in SUPPORTED_DISEASES:
        return done(STATUS_UNSUPPORTED)

    entry = copy.deepcopy(kb["entries"][did])
    out.update(remedy_available=True, matched_disease=did, remedy=entry,
               source_references=copy.deepcopy(entry["source_references"]),
               safety_disclaimer=entry["safety_disclaimer"])
    return done(STATUS_MATCHED)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic, citation-backed coffee-leaf remedy lookup.")
    ap.add_argument("--diagnosis", default=None, help="verified diagnosis key or alias (e.g. rust, leaf_miner)")
    ap.add_argument("--confidence", type=float, default=None, help="diagnosis confidence in [0, 1]")
    ap.add_argument("--min-confidence", type=float, default=0.0, help="minimum confidence to return a remedy")
    args = ap.parse_args(argv)
    try:
        res = get_remedy(args.diagnosis, args.confidence, args.min_confidence)
    except ValueError as e:
        ap.error(str(e))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
