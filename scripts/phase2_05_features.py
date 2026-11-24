"""Phase 2 / Step 5: extract colour + GLCM features for all 425 leaves (leaf pixels only).

Outputs:
  data/processed/coffee_features.csv        id, split, <features>   (no SPAD / label columns)
  data/processed/coffee_features.meta.json  feature list + extraction settings
  reports/phase2_audit/feature_summary.csv  per-feature min/max/mean/std, NaN/Inf counts
No model is trained; nothing is predicted. Labels are NOT merged into the feature file.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import pandas as pd
from _bootstrap import AUDIT_DIR, PROCESSED_DIR, ROOT

from leaf_health.data.coffee import load_coffee_records
from leaf_health.data.splits import load_split_manifest
from leaf_health.features import texture
from leaf_health.features.pipeline import EDGE_ERODE_PX, extract_features
from leaf_health.preprocessing.io import WORKING_MAX_SIDE
from leaf_health.preprocessing.segmentation import SegmentationParams

MASK_DIR = ROOT / "data" / "interim" / "masks"


def _one(args):
    cv2.setNumThreads(1)
    i, path = args
    return i, extract_features(path)


def main():
    rec = load_coffee_records()
    splits = load_split_manifest()[["id", "split"]]
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as ex:
        results = dict(ex.map(_one, [(r.id, str(r.image_path)) for r in rec.itertuples()], chunksize=8))
    feats = pd.DataFrame.from_dict(results, orient="index")
    feats.index.name = "id"
    feats = feats.reset_index()
    df = splits.merge(feats, on="id", how="inner", validate="1:1")
    assert len(df) == 425, len(df)
    fcols = [c for c in df.columns if c not in ("id", "split")]

    X = df[fcols].to_numpy(np.float64)
    n_nan, n_inf = int(np.isnan(X).sum()), int(np.isinf(X).sum())
    if n_nan or n_inf:
        raise SystemExit(f"Feature matrix has NaN={n_nan}, Inf={n_inf}")
    df.to_csv(PROCESSED_DIR / "coffee_features.csv", index=False, float_format="%.8g")

    summ = pd.DataFrame({"min": df[fcols].min(), "max": df[fcols].max(), "mean": df[fcols].mean(),
                         "std": df[fcols].std(), "n_nan": df[fcols].isna().sum(),
                         "n_inf": np.isinf(df[fcols]).sum(), "n_unique": df[fcols].nunique()})
    summ.to_csv(AUDIT_DIR / "feature_summary.csv")
    meta = {
        "n_leaves": len(df), "n_features": len(fcols),
        "feature_groups": {g: sum(c.startswith(g) for c in fcols) for g in ("rgb_", "hsv_", "lab_", "glcm_")},
        "working_resolution_max_side": WORKING_MAX_SIDE, "edge_erode_px": EDGE_ERODE_PX,
        "segmentation_params": SegmentationParams().__dict__,
        "glcm": {"levels": texture.LEVELS, "quantisation": "fixed: gray*32//256 (+1; background=0, dropped)",
                 "distances_px": list(texture.DISTANCES), "angles_deg": [0, 45, 90, 135],
                 "props": list(texture.PROPS), "angle_summary": ["mean", "range"], "symmetric": True},
        "pixels_used": "segmented leaf pixels only (mask eroded by edge_erode_px); background never enters any statistic",
        "excluded_by_design": "no vegetation indices / greenness scores; no SPAD or health labels in this file",
        "nan_count": n_nan, "inf_count": n_inf, "columns": fcols,
    }
    (PROCESSED_DIR / "coffee_features.meta.json").write_text(json.dumps(meta, indent=2))
    constant = summ.index[summ.n_unique <= 1].tolist()
    print(json.dumps({k: meta[k] for k in ("n_leaves", "n_features", "feature_groups", "nan_count", "inf_count")}, indent=1))
    print("constant features:", constant)
    print(summ.loc[[c for c in fcols if c.startswith("glcm_") and c.endswith("d1_mean")]].round(4).to_string())


if __name__ == "__main__":
    main()
