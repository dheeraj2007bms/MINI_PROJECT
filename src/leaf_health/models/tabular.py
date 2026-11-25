"""Classical tabular SPAD regressors on the 103 colour + GLCM features.

Every model is a ``sklearn.pipeline.Pipeline`` (scaler inside where relevant) so that all
preprocessing is re-fit inside each CV fold on that fold's training rows only. Hyperparameters
are chosen by ``GridSearchCV`` with 5-fold ``GroupKFold`` (groups = ``dup_group``) on TRAIN
rows only, selecting on MAE; the refit best model is then scored once on VAL.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

SEED = 20261124
N_FOLDS = 5
SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    pipeline: Pipeline
    grid: dict
    weight_param: str  # fit-param name for sample weights, e.g. "model__sample_weight"


def model_specs(n_jobs: int = -1) -> dict[str, ModelSpec]:
    def scaled(est):
        return Pipeline([("scaler", StandardScaler()), ("model", est)])

    def bare(est):
        return Pipeline([("model", est)])

    specs = [
        ModelSpec("dummy_mean", bare(DummyRegressor(strategy="mean")), {}, "model__sample_weight"),
        ModelSpec("ridge", scaled(Ridge()), {"model__alpha": np.logspace(-3, 4, 15).tolist()}, "model__sample_weight"),
        ModelSpec("elasticnet", scaled(ElasticNet(max_iter=100_000, tol=1e-4, random_state=SEED)),
                  {"model__alpha": np.logspace(-3, 1, 9).tolist(), "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]},
                  "model__sample_weight"),
        ModelSpec("svr_rbf", scaled(SVR(kernel="rbf")),
                  {"model__C": [1, 3, 10, 30, 100, 300], "model__epsilon": [0.1, 0.5, 1.0, 2.0],
                   "model__gamma": ["scale", 0.001, 0.003, 0.01, 0.03]}, "model__sample_weight"),
        ModelSpec("random_forest", bare(RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=n_jobs)),
                  {"model__max_features": [0.2, 0.33, 0.5, 1.0], "model__min_samples_leaf": [1, 2, 4, 8]},
                  "model__sample_weight"),
        ModelSpec("extra_trees", bare(ExtraTreesRegressor(n_estimators=500, random_state=SEED, n_jobs=n_jobs)),
                  {"model__max_features": [0.2, 0.33, 0.5, 1.0], "model__min_samples_leaf": [1, 2, 4, 8]},
                  "model__sample_weight"),
        ModelSpec("hist_gbr", bare(HistGradientBoostingRegressor(max_iter=300, early_stopping=False, random_state=SEED)),
                  {"model__learning_rate": [0.03, 0.06, 0.1], "model__max_leaf_nodes": [7, 15, 31],
                   "model__min_samples_leaf": [5, 10, 20], "model__l2_regularization": [0.0, 1.0]},
                  "model__sample_weight"),
    ]
    return {s.name: s for s in specs}


def group_kfold() -> GroupKFold:
    return GroupKFold(n_splits=N_FOLDS)  # deterministic (no shuffling) given the groups


@dataclass
class TuneResult:
    name: str
    best_params: dict
    best_estimator: Pipeline
    cv: dict  # metric -> (mean, std) over the 5 folds for the best params
    n_candidates: int


def tune(spec: ModelSpec, X: np.ndarray, y: np.ndarray, groups: np.ndarray,
         sample_weight: np.ndarray | None = None, n_jobs: int = -1) -> TuneResult:
    """Grid search on TRAIN only (GroupKFold), refit on all train rows with the best params.
    CV scores are unweighted even when training uses sample weights."""
    grid = spec.grid or {}
    gs = GridSearchCV(spec.pipeline, grid or [{}], scoring=SCORING, refit="mae", cv=group_kfold(),
                      n_jobs=n_jobs, error_score="raise")
    fit_params = {spec.weight_param: sample_weight} if sample_weight is not None else {}
    gs.fit(X, y, groups=groups, **fit_params)
    i = gs.best_index_
    r = gs.cv_results_
    cv = {m: (float(-r[f"mean_test_{m}"][i]) if m != "r2" else float(r[f"mean_test_{m}"][i]),
              float(r[f"std_test_{m}"][i])) for m in SCORING}
    return TuneResult(spec.name, gs.best_params_, gs.best_estimator_, cv, len(r["params"]))


def oof_predictions(estimator: Pipeline, X, y, groups, sample_weight=None, weight_param="model__sample_weight"):
    """Out-of-fold TRAIN predictions with the same GroupKFold folds (for stacking / OOF analysis)."""
    params = {weight_param: sample_weight} if sample_weight is not None else None
    return cross_val_predict(estimator, X, y, groups=groups, cv=group_kfold(), params=params)
