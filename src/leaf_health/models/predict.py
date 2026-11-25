"""Inference: leaf image path -> estimated SPAD + QC flags.

    from leaf_health.models.predict import predict_spad
    predict_spad("leaf.jpg")                      # uses models/spad_candidate.json
    predict_spad("leaf.jpg", "models/<other>.json")

Pipeline (identical to training): load_working_rgb (EXIF-oriented, 1024 px) -> segment_leaf ->
  tabular: extract_features_from_arrays -> fitted sklearn Pipeline
  cnn:     leaf_crop -> ResNet18 (CPU, eval mode)
The returned estimate is a model output trained on measured SPAD-meter readings of coffee
leaves photographed on light paper; QC flags mark inputs outside that domain.

CLI:  python -m leaf_health.models.predict <image> [<metadata.json>]
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from leaf_health.config import PROJECT_ROOT
from leaf_health.features.pipeline import extract_features_from_arrays
from leaf_health.preprocessing.io import load_working_rgb
from leaf_health.preprocessing.segmentation import segment_leaf

DEFAULT_META = PROJECT_ROOT / "models" / "spad_candidate.json"
BLOCKING_SEG_FLAGS = {"empty_mask", "tiny_mask", "near_full_frame", "fragmented"}
OOD_MARGIN = 0.10  # feature counts as out-of-range if beyond train [min, max] by >10 % of the range


@lru_cache(maxsize=4)
def _load(meta_path: str):
    meta = json.loads(Path(meta_path).read_text())
    art = PROJECT_ROOT / meta["artifact"]
    if meta["kind"] == "tabular":
        import joblib
        return meta, joblib.load(art)
    if meta["kind"] == "cnn":
        import torch
        from leaf_health.models.cnn import build_model
        torch.set_num_threads(1)  # deterministic CPU inference
        m = build_model(pretrained=False)
        m.load_state_dict(torch.load(art, map_location="cpu", weights_only=True))
        m.eval()
        return meta, m
    raise ValueError(f"unknown model kind {meta['kind']}")


def predict_spad(image_path: str | Path, meta_path: str | Path = DEFAULT_META) -> dict:
    meta, model = _load(str(meta_path))
    rgb = load_working_rgb(image_path)
    seg = segment_leaf(rgb)
    qc = {"segmentation_flags": list(seg.flags), "mask_coverage": round(float(seg.coverage), 4)}
    blocking = sorted(BLOCKING_SEG_FLAGS & set(seg.flags))
    if blocking:
        return {"spad": None, "model": meta["name"], "ok": False,
                "qc": qc | {"segmentation_failure": True, "reason": f"segmentation failed: {blocking}"}}
    qc["segmentation_failure"] = False

    if meta["kind"] == "tabular":
        feats = extract_features_from_arrays(rgb, seg.mask)
        names = meta["feature_names"]
        x = np.array([[feats[n] for n in names]], dtype=np.float64)
        lo, hi = np.array(meta["train_feature_min"]), np.array(meta["train_feature_max"])
        pad = OOD_MARGIN * (hi - lo)
        ood = [n for n, v, a, b in zip(names, x[0], lo - pad, hi + pad) if v < a or v > b]
        qc["n_features_out_of_train_range"] = len(ood)
        qc["features_out_of_train_range"] = ood[:10]
        spad = float(model.predict(x)[0])
    else:
        import torch
        from leaf_health.models.cnn import leaf_crop, predict
        crop = leaf_crop(rgb, seg.mask)
        spad = float(predict(model, crop[None], meta["target_mean"], meta["target_std"], torch.device("cpu"))[0])

    lo_t, hi_t = meta["train_target_range"]
    qc["prediction_outside_train_target_range"] = not (lo_t <= spad <= hi_t)
    qc["finite"] = bool(np.isfinite(spad))
    ok = qc["finite"] and not qc["segmentation_failure"]
    return {"spad": round(spad, 3), "model": meta["name"], "ok": ok, "qc": qc}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m leaf_health.models.predict <image> [<metadata.json>]")
    print(json.dumps(predict_spad(sys.argv[1], *(sys.argv[2:3] or [DEFAULT_META])), indent=2))
