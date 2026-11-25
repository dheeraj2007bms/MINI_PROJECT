"""Regression metrics for SPAD estimation, overall and stratified by within-leaf variance."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import max_error, mean_absolute_error, mean_squared_error, r2_score

from leaf_health.models.data import HIGH_VARIANCE_STD


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, np.float64)
    y_pred = np.asarray(y_pred, np.float64)
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError("y_true and y_pred must be 1-D arrays of equal length")
    if not np.isfinite(y_pred).all():
        raise ValueError("non-finite predictions")
    out = {"n": int(y_true.size),
           "mae": float(mean_absolute_error(y_true, y_pred)),
           "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
           "max_error": float(max_error(y_true, y_pred)),
           "bias": float(np.mean(y_pred - y_true))}
    out["r2"] = float(r2_score(y_true, y_pred)) if y_true.size >= 2 else float("nan")
    return out


def stratified_metrics(y_true, y_pred, reading_std, threshold: float = HIGH_VARIANCE_STD) -> dict[str, dict]:
    """Overall metrics plus low-variance (std <= threshold) and high-variance (std > threshold) strata."""
    y_true, y_pred, s = (np.asarray(a, np.float64) for a in (y_true, y_pred, reading_std))
    lo, hi = s <= threshold, s > threshold
    res = {"overall": regression_metrics(y_true, y_pred)}
    res["low_var"] = regression_metrics(y_true[lo], y_pred[lo]) if lo.sum() else {"n": 0}
    res["high_var"] = regression_metrics(y_true[hi], y_pred[hi]) if hi.sum() else {"n": 0}
    return res


def flatten(strat: dict[str, dict], prefix: str = "val") -> dict[str, float]:
    return {f"{prefix}_{k}_{m}" if k != "overall" else f"{prefix}_{m}": v
            for k, d in strat.items() for m, v in d.items()}
