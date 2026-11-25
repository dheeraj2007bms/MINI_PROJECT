"""Gated SPAD inference: detect -> validate -> UNTOUCHED ``leaf_health.models.predict.predict_spad``.

    from leaf_health.validation.gated_spad import detect_validate_and_predict_spad
    r = detect_validate_and_predict_spad("leaf.jpg")

The frozen SPAD model and ``predict.py`` are not modified. By default the ORIGINAL image path is
passed to ``predict_spad`` so the SPAD output is bit-identical to the Phase 3B-verified path.
With ``use_detector_crop=True`` the detector crop is written to a temporary lossless PNG and
passed instead; the result is then flagged ``out_of_domain_crop_warning: True`` because the SPAD
model was trained on whole photos of detached leaves on light neutral paper, not on crops of
other (e.g. cluttered) scenes.

CLI:  PYTHONPATH=src .venv/bin/python -m leaf_health.validation.gated_spad <image> [--crop] [--device mps]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2

from leaf_health.validation import UNVERIFIED
from leaf_health.validation import leaf_detector, leaf_validator

CAVEATS = {
    "fake_leaf_rejection": UNVERIFIED,
    "cluttered_background_detection": UNVERIFIED,
    "spad_model_domain": "single detached coffee leaf, top-down, light neutral paper, realme 9 phone, indoor light",
}


def _spad(image_path):
    # imported lazily and looked up at call time so the frozen predictor stays the single source of truth
    from leaf_health.models.predict import predict_spad
    return predict_spad(image_path)


def detect_validate_and_predict_spad(image_path, use_detector_crop: bool = False, *, device: str = "cpu",
                                     detector_kwargs: dict | None = None, validator_thresholds: dict | None = None,
                                     pad_fraction: float = 0.08) -> dict:
    image_path = Path(image_path)
    rgb = leaf_detector.as_rgb(image_path)
    base = {"image": str(image_path), "use_detector_crop": bool(use_detector_crop), "caveats": CAVEATS}

    det = leaf_detector.detect_leaf(rgb, device=device, **(detector_kwargs or {}))
    if not det["leaf_detected"]:
        return base | {"accepted": False, "rejection_stage": "detection", "detection": det,
                       "validation": None, "spad_result": None, "out_of_domain_crop_warning": False}

    crop = leaf_detector.crop_detected_leaf(rgb, det["primary_box"], pad_fraction)
    val = leaf_validator.validate_leaf(crop, validator_thresholds, device=device)
    if not val["is_valid_leaf"]:
        return base | {"accepted": False, "rejection_stage": "validation", "detection": det,
                       "validation": val, "spad_result": None, "out_of_domain_crop_warning": False}

    if use_detector_crop:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "detector_crop.png"
            cv2.imwrite(str(p), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
            spad = _spad(p)
    else:
        spad = _spad(image_path)
    return base | {"accepted": True, "rejection_stage": None, "detection": det, "validation": val,
                   "spad_result": spad, "out_of_domain_crop_warning": bool(use_detector_crop)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Gated SPAD: detect -> validate -> frozen predict_spad")
    ap.add_argument("image")
    ap.add_argument("--crop", action="store_true", help="feed the detector crop to SPAD (flags out_of_domain_crop_warning)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    a = ap.parse_args(argv)
    print(json.dumps(detect_validate_and_predict_spad(a.image, a.crop, device=a.device), indent=2))


if __name__ == "__main__":
    sys.exit(main())
