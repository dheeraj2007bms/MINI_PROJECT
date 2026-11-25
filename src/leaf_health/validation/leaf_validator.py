"""Zero-shot leaf validator: real leaf vs fake leaf vs drawing vs non-leaf (SigLIP base, via transformers).

    from leaf_health.validation.leaf_validator import validate_leaf
    v = validate_leaf(leaf_crop_rgb)              # or a path; JSON-serialisable dict

Scoring: the image is scored against one text prompt per category. ``*_score`` fields are the
softmax over the four SigLIP logits (relative probabilities, sum to 1); ``all_prompt_scores`` also
gives each prompt's raw logit and SigLIP's native per-prompt sigmoid.

Decision rule (two stages):
  1. Leaf vs drawing vs non-leaf: compare logsumexp(real, fake) [= "any leaf photo"] with the
     drawing and non-leaf logits; the largest wins -> REJECT_DRAWING / REJECT_NON_LEAF.
  2. Real vs fake: ``real_vs_fake_margin`` = logit(real) - logit(fake) = log(real_score/fake_score).
     REJECT_FAKE_LEAF if margin < ``fake_margin_threshold``.

Why not plain argmax: measured on TRAIN coffee leaves in Phase 4A, SigLIP assigns most genuine,
glossy coffee leaves a higher "artificial plastic or silk fake leaf" score than "real natural
leaf" (argmax accepted only 8-12 % of real train leaves). The fake threshold is therefore
calibrated one-class on genuine leaves: it is the 1st percentile of the margin over all 298
TRAIN leaves (detector crop), i.e. a target false-reject rate of ~1 % on in-domain real leaves.
Its ability to reject physical plastic/silk leaves has NOT been measured
(UNVERIFIED_PENDING_CUSTOM_SAMPLES). The margin is also negatively correlated with SPAD
(dark, glossy, healthy leaves look more "plastic"), so false rejects concentrate at high SPAD.

CLI:  PYTHONPATH=src .venv/bin/python -m leaf_health.validation.leaf_validator <image> [--device mps]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from functools import lru_cache

import numpy as np

from leaf_health.validation import UNVERIFIED
from leaf_health.validation.leaf_detector import as_rgb, resolve_device

MODEL_ID = "google/siglip-base-patch16-224"
CATEGORIES = ("real_leaf", "fake_leaf", "drawing", "non_leaf")
PROMPTS = {
    "real_leaf": "a close-up photograph of a real natural plant leaf",
    "fake_leaf": "an artificial plastic or silk fake plant leaf",
    "drawing": "a drawing, illustration, cartoon, or printed picture of a leaf",
    "non_leaf": "an everyday object or scene that is not a plant leaf",
}
# Calibrated by scripts/phase4a_calibrate_validator.py on the 298 TRAIN leaves (detector crops):
# 1st percentile of real_vs_fake_margin. See reports/phase4_validation/validator_calibration_train.json.
FAKE_MARGIN_THRESHOLD = -4.3966
DEFAULT_THRESHOLDS = {
    "fake_margin_threshold": FAKE_MARGIN_THRESHOLD,
    "fake_margin_calibration": "1st percentile of margin on 298 train coffee leaves (detector crops); "
                               "target ~1% false-reject on in-domain real leaves",
    "fake_rejection_capability": UNVERIFIED,
}
DECISIONS = {"real_leaf": "ACCEPT_REAL_LEAF", "fake_leaf": "REJECT_FAKE_LEAF",
             "drawing": "REJECT_DRAWING", "non_leaf": "REJECT_NON_LEAF"}


@lru_cache(maxsize=2)
def _load(device: str = "cpu"):
    import torch
    from transformers import AutoModel, AutoProcessor
    torch.manual_seed(0)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    return processor, model


def prompt_logits(image, device: str = "cpu") -> np.ndarray:
    """SigLIP logits (scale*cos + bias) of the image against PROMPTS, in CATEGORIES order."""
    import torch
    from PIL import Image
    device = resolve_device(device)
    processor, model = _load(device)
    inputs = processor(text=[PROMPTS[c] for c in CATEGORIES], images=Image.fromarray(as_rgb(image)),
                       padding="max_length", return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inputs)
    return out.logits_per_image[0].float().cpu().numpy().astype(np.float64)


def _logsumexp(a: np.ndarray) -> float:
    m = float(np.max(a))
    return m + math.log(float(np.sum(np.exp(a - m))))


def decide(logits, thresholds: dict | None = None, *, device: str = "cpu") -> dict:
    """Pure decision logic from the four category logits (testable without the model)."""
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    L = np.asarray(logits, np.float64)
    if L.shape != (4,) or not np.isfinite(L).all():
        raise ValueError("expected 4 finite logits ordered as " + ", ".join(CATEGORIES))
    soft = np.exp(L - L.max())
    soft /= soft.sum()
    sig = 1.0 / (1.0 + np.exp(-L))
    margin = float(L[0] - L[1])
    stage1 = {"leaf_photo": _logsumexp(L[:2]), "drawing": float(L[2]), "non_leaf": float(L[3])}
    winner = max(stage1, key=stage1.get)
    if winner == "drawing":
        cat = "drawing"
    elif winner == "non_leaf":
        cat = "non_leaf"
    elif margin < th["fake_margin_threshold"]:
        cat = "fake_leaf"
    else:
        cat = "real_leaf"
    return {
        "is_valid_leaf": cat == "real_leaf",
        "decision": DECISIONS[cat],
        "real_leaf_score": round(float(soft[0]), 6),
        "fake_leaf_score": round(float(soft[1]), 6),
        "drawing_score": round(float(soft[2]), 6),
        "non_leaf_score": round(float(soft[3]), 6),
        "real_vs_fake_margin": round(margin, 6),
        "stage1_winner": winner,
        "all_prompt_scores": [{"category": c, "prompt": PROMPTS[c], "logit": round(float(l), 6),
                               "sigmoid": round(float(s), 8), "softmax": round(float(p), 6)}
                              for c, l, s, p in zip(CATEGORIES, L, sig, soft)],
        "thresholds": th,
        "model_id": MODEL_ID,
        "device": device,
    }


def validate_leaf(image, thresholds: dict | None = None, *, device: str = "cpu") -> dict:
    return decide(prompt_logits(image, device=device), thresholds, device=device)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Zero-shot real/fake/drawing/non-leaf validator (SigLIP)")
    ap.add_argument("image")
    ap.add_argument("--fake-margin-threshold", type=float, default=FAKE_MARGIN_THRESHOLD)
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    a = ap.parse_args(argv)
    print(json.dumps(validate_leaf(a.image, {"fake_margin_threshold": a.fake_margin_threshold}, device=a.device), indent=2))


if __name__ == "__main__":
    sys.exit(main())
