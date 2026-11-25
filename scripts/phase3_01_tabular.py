"""Phase 3A / Steps 1-3: dummy baseline, tuned tabular models, high-variance ablation (TRAIN/VAL only).

Outputs -> reports/phase3_spad/:
  tabular_comparison.csv, ablation_results.csv, tabular_best_params.json,
  tabular_cv_results/<model>.csv, oof_train_<model>.csv, val_predictions_<model>[_<variant>].csv
  models/tabular_<model>.joblib (fitted on TRAIN only)
"""

from __future__ import annotations

import json
import time

import _bootstrap  # noqa: F401
import joblib
import numpy as np
import pandas as pd
from _bootstrap import ROOT

from leaf_health.models.data import HIGH_VARIANCE_STD, TARGET, inverse_variance_weights, load_dev_frame, xy
from leaf_health.models.metrics import flatten, regression_metrics, stratified_metrics
from leaf_health.models.tabular import N_FOLDS, model_specs, oof_predictions, tune

OUT = ROOT / "reports" / "phase3_spad"
MODELS = ROOT / "models"
(OUT / "tabular_cv_results").mkdir(parents=True, exist_ok=True)
MODELS.mkdir(exist_ok=True)
WEIGHT_EPS = 1.0


def main():
    df = load_dev_frame()
    tr, va = df[df.split == "train"].reset_index(drop=True), df[df.split == "val"].reset_index(drop=True)
    assert set(tr.split) == {"train"} and set(va.split) == {"val"}
    Xtr, ytr = xy(tr)
    Xva, yva = xy(va)
    g = tr.dup_group.to_numpy()

    specs = model_specs()
    rows, params, tuned = [], {}, {}
    for name, spec in specs.items():
        t0 = time.time()
        res = tune(spec, Xtr, ytr, g)
        pred = res.best_estimator.predict(Xva)
        strat = stratified_metrics(yva, pred, va.spad_reading_std)
        tuned[name] = res
        params[name] = {k: (v if not isinstance(v, np.generic) else v.item()) for k, v in res.best_params.items()}
        rows.append({"model": name, "variant": "unweighted_mean_target", "n_grid": res.n_candidates,
                     "cv_mae_mean": res.cv["mae"][0], "cv_mae_std": res.cv["mae"][1],
                     "cv_rmse_mean": res.cv["rmse"][0], "cv_rmse_std": res.cv["rmse"][1],
                     "cv_r2_mean": res.cv["r2"][0], "cv_r2_std": res.cv["r2"][1],
                     **flatten(strat), "fit_seconds": round(time.time() - t0, 1)})
        pd.DataFrame({"id": va.id, "y_true": yva, "y_pred": pred, "spad_reading_std": va.spad_reading_std}) \
            .to_csv(OUT / f"val_predictions_{name}.csv", index=False)
        joblib.dump(res.best_estimator, MODELS / f"tabular_{name}.joblib")
        print(f"{name:14s} CV MAE {res.cv['mae'][0]:.2f}±{res.cv['mae'][1]:.2f}  "
              f"VAL MAE {strat['overall']['mae']:.2f} RMSE {strat['overall']['rmse']:.2f} R2 {strat['overall']['r2']:.3f}  "
              f"({time.time()-t0:.0f}s) {params[name]}", flush=True)

    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "tabular_comparison.csv", index=False)
    (OUT / "tabular_best_params.json").write_text(json.dumps(params, indent=2))

    # ---- OOF train predictions (same GroupKFold folds) for every tuned model ----
    for name, res in tuned.items():
        oof = oof_predictions(res.best_estimator, Xtr, ytr, g)
        pd.DataFrame({"id": tr.id, "y_true": ytr, "oof_pred": oof}).to_csv(OUT / f"oof_train_{name}.csv", index=False)

    # ---- Step 3: ablation on top-2 real models by TRAIN-CV MAE (val not used for this choice) ----
    real = comp[comp.model != "dummy_mean"].sort_values("cv_mae_mean")
    top2 = real.model.head(2).tolist()
    w = inverse_variance_weights(tr.spad_reading_std.to_numpy(), eps=WEIGHT_EPS)
    ess = w.sum() ** 2 / (w ** 2).sum()
    abl = []
    for name in top2:
        spec = specs[name]
        for variant, y_fit, sw in [("A_unweighted_mean", ytr, None),
                                   ("B_inverse_variance_weighted_mean", ytr, w),
                                   ("C_median5_target", tr.spad_median5.to_numpy(), None)]:
            res = tune(spec, Xtr, y_fit, g, sample_weight=sw)  # re-tuned per variant, train only
            pred = res.best_estimator.predict(Xva)
            strat = stratified_metrics(yva, pred, va.spad_reading_std)  # always vs spad_mean_computed, unweighted
            abl.append({"model": name, "variant": variant,
                        "cv_mae_mean_vs_fit_target": res.cv["mae"][0], "cv_mae_std": res.cv["mae"][1],
                        **flatten(strat), "best_params": json.dumps({k: (v.item() if isinstance(v, np.generic) else v)
                                                                     for k, v in res.best_params.items()})})
            pd.DataFrame({"id": va.id, "y_true": yva, "y_pred": pred, "spad_reading_std": va.spad_reading_std}) \
                .to_csv(OUT / f"val_predictions_{name}_{variant}.csv", index=False)
            print(f"ABLATION {name:12s} {variant:34s} VAL MAE {strat['overall']['mae']:.2f} "
                  f"lowvar {strat['low_var']['mae']:.2f} highvar(n={strat['high_var']['n']}) {strat['high_var'].get('mae', float('nan')):.2f}",
                  flush=True)
    abl = pd.DataFrame(abl)
    abl.to_csv(OUT / "ablation_results.csv", index=False)
    meta = {"top2_by_train_cv_mae": top2, "weight_formula": f"1/(spad_reading_std^2 + {WEIGHT_EPS}), mean-normalised on train",
            "weight_min": float(w.min()), "weight_max": float(w.max()), "effective_sample_size": float(ess),
            "n_train": len(tr), "n_val": len(va), "high_var_threshold": HIGH_VARIANCE_STD,
            "n_val_high_var": int((va.spad_reading_std > HIGH_VARIANCE_STD).sum()),
            "n_train_high_var": int((tr.spad_reading_std > HIGH_VARIANCE_STD).sum()), "folds": N_FOLDS}
    (OUT / "ablation_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
