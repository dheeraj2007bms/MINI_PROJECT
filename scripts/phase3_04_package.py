"""Phase 3A / Step 6: write metadata JSON for candidate model artefacts (TRAIN-only statistics).

Usage: python scripts/phase3_04_package.py --candidate <key> [--also <key> ...]
  keys: tabular model names (e.g. svr_rbf, extra_trees) or cnn_resnet18_fixed_epoch / cnn_resnet18_best_val_ckpt
Writes models/<key>.json for each, and models/spad_candidate.json (copy of the candidate's metadata),
which is what predict.py loads by default. The candidate is NOT evaluated on test here.
"""

from __future__ import annotations

import argparse
import hashlib
import json

import _bootstrap  # noqa: F401
import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from _bootstrap import ROOT

from leaf_health.data.splits import MANIFEST_PATH, manifest_sha256
from leaf_health.features.pipeline import EDGE_ERODE_PX
from leaf_health.models.data import TARGET, feature_columns, load_dev_frame, xy
from leaf_health.preprocessing.io import WORKING_MAX_SIDE
from leaf_health.preprocessing.segmentation import SegmentationParams

OUT = ROOT / "reports" / "phase3_spad"
MODELS = ROOT / "models"


def val_metrics(key: str) -> dict:
    comp = pd.read_csv(OUT / "model_comparison_val.csv").set_index("model")
    r = comp.loc[key]
    return {k: (None if pd.isna(v) else (float(v) if isinstance(v, (int, float, np.number)) else v)) for k, v in r.items()}


def build(key: str, tr: pd.DataFrame) -> dict:
    common = {
        "name": key, "target": TARGET, "target_definition": "mean of 5 SPAD-meter readings per leaf (coffee.xlsx)",
        "train_target_range": [float(tr[TARGET].min()), float(tr[TARGET].max())],
        "trained_on": "train split only (298 leaves); val used for evaluation; test split LOCKED/unseen",
        "n_train": int(len(tr)),
        "train_ids_sha256": hashlib.sha256(",".join(tr.id).encode()).hexdigest(),
        "split_manifest": str(MANIFEST_PATH.relative_to(ROOT)), "split_manifest_sha256": manifest_sha256(),
        "preprocessing": {"loader": "load_working_rgb (EXIF orientation applied)", "working_max_side": WORKING_MAX_SIDE,
                          "segmentation": SegmentationParams().__dict__, "feature_mask_erode_px": EDGE_ERODE_PX},
        "seed": 20261124, "validation_metrics": val_metrics(key),
        "versions": {"sklearn": sklearn.__version__, "torch": torch.__version__},
        "domain": "single detached coffee leaf, top-down, light neutral paper, realme 9 phone, indoor light",
    }
    if key.startswith("cnn_"):
        cm = json.loads((OUT / "cnn_meta.json").read_text())
        return common | {"kind": "cnn", "artifact": f"models/{key}.pt", "architecture": "torchvision resnet18, fc->Dropout(0.2)+Linear(512,1)",
                         "input": "leaf_crop: eroded mask, background=ImageNet mean, square pad, 224x224, ImageNet normalisation",
                         "target_mean": cm["target_stats_train_only"]["y_mean"], "target_std": cm["target_stats_train_only"]["y_std"],
                         "epoch": cm["models"][key]["epoch"], "epoch_selection": cm["models"][key]["selection"],
                         "train_config": cm["train_config"], "cv_5fold_train": cm["cv"]}
    art = MODELS / f"tabular_{key}.joblib"
    model = joblib.load(art)
    X, _ = xy(tr)
    params = json.loads((OUT / "tabular_best_params.json").read_text())[key]
    return common | {"kind": "tabular", "artifact": str(art.relative_to(ROOT)), "estimator": repr(model),
                     "hyperparameters": params, "feature_names": feature_columns(),
                     "train_feature_min": X.min(axis=0).tolist(), "train_feature_max": X.max(axis=0).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--also", nargs="*", default=[])
    a = ap.parse_args()
    df = load_dev_frame()
    tr = df[df.split == "train"].reset_index(drop=True)
    for key in [a.candidate, *a.also]:
        meta = build(key, tr)
        (MODELS / f"{key}.json").write_text(json.dumps(meta, indent=2))
        print("wrote", MODELS / f"{key}.json")
    cand = json.loads((MODELS / f"{a.candidate}.json").read_text()) | {"frozen_candidate_for_phase3B": True}
    (MODELS / "spad_candidate.json").write_text(json.dumps(cand, indent=2))
    print("candidate ->", a.candidate)


if __name__ == "__main__":
    main()
