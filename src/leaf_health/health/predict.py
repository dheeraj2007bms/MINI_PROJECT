"""Inference for the BRACOL coffee-leaf stress classifier.

    from leaf_health.health.predict import predict_health, is_available
    r = predict_health("leaf.jpg")            # or an RGB uint8 array

Returns independent per-class probabilities (multi-label sigmoid outputs; they do not sum to 1), the
classes at/above their validation-tuned thresholds, and ``predicted_class`` = the most probable detected
class, or ``no_annotated_symptom`` when none is detected (never "healthy": BRACOL's empty-annotation images
were not verified as healthy). torch/torchvision are imported lazily.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from leaf_health.config import PROJECT_ROOT
from leaf_health.data.bracol import LABELS, NO_SYMPTOM, REMEDY_KEYS
from leaf_health.health import MODEL_ID

CKPT_PATH = PROJECT_ROOT / "models" / "bracol_health_best.pt"
CANDIDATE_PATH = PROJECT_ROOT / "models" / "bracol_health_candidate.json"
TEST_METRICS_PATH = PROJECT_ROOT / "reports" / "phase4b_health" / "test_metrics.json"

DOMAIN_CAVEATS = [
    "Trained on BRACOL only: Arabica coffee, one detached leaf photographed on light paper (Brazil).",
    "Classes: Cercospora (brown eye spot), Miner (leaf miner), Phoma, Rust. Other diseases, pests, nutrient "
    "disorders and other crops are outside the model's scope and will be forced into these classes or into "
    "'no_annotated_symptom'.",
    "Multi-label: probabilities are independent per class and do not sum to 1; several stresses can be detected.",
    "'no_annotated_symptom' means no trained class reached its threshold. It is NOT a verified 'healthy' verdict "
    "(BRACOL's empty-annotation images were not verified as healthy).",
    "Not validated on the project's own coffee SPAD photos (no disease ground truth exists for them).",
    "Image-level labels were derived from lesion bounding boxes; the model does not localise lesions.",
]


def is_available() -> bool:
    return CKPT_PATH.exists() and CANDIDATE_PATH.exists()


def candidate() -> dict:
    return json.loads(CANDIDATE_PATH.read_text())


def benchmark() -> dict:
    """Validation metrics from the candidate + the one-time locked TEST metrics if they exist."""
    c = candidate()
    out = {"val_at_tuned_thresholds": c["val_metrics_at_tuned_thresholds"], "n_val": c["n_val"],
           "test": None}
    if TEST_METRICS_PATH.exists():
        t = json.loads(TEST_METRICS_PATH.read_text())
        m = t["metrics_at_val_tuned_thresholds"]
        out["test"] = {"n": m["n"], "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
                       "macro_balanced_accuracy": m["macro_balanced_accuracy"], "macro_auroc": m["macro_auroc"],
                       "per_label_f1": {k: m["per_label"][k]["f1"] for k in LABELS},
                       "macro_f1_ci95": t.get("bootstrap_ci95", {}).get("macro_f1")}
    return out


@lru_cache(maxsize=4)
def _load(device: str):
    import torch
    from leaf_health.health.train import build_model
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    if ck["model_id"] != MODEL_ID or list(ck["labels"]) != list(LABELS):
        raise RuntimeError("checkpoint does not match the expected BRACOL model/labels")
    model = build_model(pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.eval().to(device)
    return model, [float(t) for t in ck["thresholds"]]


def predict_health(image, device: str = "cpu") -> dict:
    """Classify one leaf image (path or RGB uint8 array)."""
    import torch
    from leaf_health.health.dataset import eval_tensor, load_rgb
    rgb = load_rgb(image) if isinstance(image, (str, Path)) else np.asarray(image)
    model, thr = _load(device)
    with torch.no_grad():
        prob = torch.sigmoid(model(eval_tensor(rgb).unsqueeze(0).to(device))).float().cpu().numpy()[0]
    probs = {k: round(float(p), 6) for k, p in zip(LABELS, prob)}
    detected = sorted(({"class": k, "remedy_key": REMEDY_KEYS[k], "probability": probs[k], "threshold": t}
                       for k, t in zip(LABELS, thr) if probs[k] >= t), key=lambda d: -d["probability"])
    if detected:
        pred, conf = detected[0]["class"], detected[0]["probability"]
    else:
        pred, conf = NO_SYMPTOM, round(float(min(1 - probs[k] for k in LABELS)), 6)
    return {
        "model_id": MODEL_ID,
        "task": "multi-label Arabica coffee leaf biotic-stress classification (BRACOL)",
        "predicted_class": pred,
        "remedy_key": REMEDY_KEYS.get(pred),
        "confidence": conf,
        "confidence_definition": ("probability of the predicted class" if detected else
                                  "min over classes of (1 - probability): how far every class is from being detected"),
        "probabilities": probs,
        "detected_stresses": detected,
        "thresholds": dict(zip(LABELS, thr)),
        "no_annotated_symptom": not detected,
        "device": device,
        "caveats": list(DOMAIN_CAVEATS),
    }
