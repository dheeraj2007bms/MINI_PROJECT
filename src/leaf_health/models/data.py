"""Development-data access for SPAD regression — TRAIN and VAL only.

The locked test split is filtered out at the earliest possible point: rows whose manifest
split is "test" are dropped immediately after the CSVs are read, before any column other
than ``id``/``split`` is touched, and nothing downstream ever receives them. This module
never calls ``get_split_ids`` and never passes the test-unlock flag.

Columns returned by ``load_dev_frame``:
  id, split, dup_group, <103 features>, spad_mean_computed (primary target),
  spad_median5 (ablation target), spad_reading_std, SPAD_1..SPAD_5
``health_label_raw`` is deliberately NOT returned (not an input, not interpreted).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from leaf_health.config import PROJECT_ROOT
from leaf_health.data.splits import MANIFEST_PATH, load_split_manifest

FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "coffee_features.csv"
FEATURES_META_PATH = PROJECT_ROOT / "data" / "processed" / "coffee_features.meta.json"
DEV_SPLITS = ("train", "val")
TARGET = "spad_mean_computed"
READINGS = ["SPAD_1", "SPAD_2", "SPAD_3", "SPAD_4", "SPAD_5"]
HIGH_VARIANCE_STD = 7.19  # Tukey upper fence of spad_reading_std from the Phase 2 audit


class TestDataAccessError(RuntimeError):
    __test__ = False


def feature_columns() -> list[str]:
    return list(json.loads(FEATURES_META_PATH.read_text())["columns"])


def _drop_test(df: pd.DataFrame, split_col: str = "split") -> pd.DataFrame:
    out = df[df[split_col].isin(DEV_SPLITS)].copy()
    if out[split_col].eq("test").any():  # defensive; cannot happen after isin
        raise TestDataAccessError("test rows leaked into development data")
    return out.reset_index(drop=True)


def load_dev_frame() -> pd.DataFrame:
    """Train+val rows joined from the split manifest, feature table and SPAD records."""
    manifest = _drop_test(load_split_manifest(MANIFEST_PATH))  # hash-verified manifest
    feats = pd.read_csv(FEATURES_PATH)
    feats = _drop_test(feats)
    fcols = feature_columns()

    # Raw readings for the median-of-5 ablation target (dev ids only).
    from leaf_health.data.coffee import load_coffee_records
    rec = load_coffee_records()
    rec = rec[rec.id.isin(manifest.id)][["id", *READINGS]]

    df = (manifest[["id", "split", "dup_group", "spad_mean_computed", "spad_reading_std"]]
          .merge(feats[["id", "split", *fcols]], on=["id", "split"], how="inner", validate="1:1")
          .merge(rec, on="id", how="inner", validate="1:1"))
    df["spad_median5"] = np.median(df[READINGS].to_numpy(), axis=1)
    if len(df) != len(manifest):
        raise RuntimeError(f"join lost rows: {len(df)} vs {len(manifest)}")
    if not set(df.split) <= set(DEV_SPLITS):
        raise TestDataAccessError("non-dev split present")
    num = lambda s: s.str.extract(r"(\d+)$", expand=False).astype(int)  # noqa: E731
    return df.sort_values("id", key=num).reset_index(drop=True)


def xy(df: pd.DataFrame, target: str = TARGET) -> tuple[np.ndarray, np.ndarray]:
    return df[feature_columns()].to_numpy(np.float64), df[target].to_numpy(np.float64)


def inverse_variance_weights(reading_std: np.ndarray, eps: float = 1.0) -> np.ndarray:
    """w_i = 1 / (std_i^2 + eps), normalised to mean 1 over the rows given (train only)."""
    w = 1.0 / (np.asarray(reading_std, np.float64) ** 2 + eps)
    return w / w.mean()
