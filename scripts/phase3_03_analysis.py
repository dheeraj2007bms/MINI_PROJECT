"""Phase 3A / Steps 4.5 + 5: fusion check, consolidated comparison, validation error analysis,
permutation importance. TRAIN/VAL only.

Fusion: blend weight w for  w*tabular + (1-w)*cnn  is chosen on TRAIN out-of-fold predictions
(same GroupKFold folds for both models); a non-negative ridge meta-learner is also fit on the
same OOF matrix. Both are then applied once to VAL predictions of the full-train models.

Usage: python scripts/phase3_03_analysis.py [--best MODEL_KEY]   (default: lowest val MAE among
       non-optimistic candidates; the CNN best-val checkpoint is never auto-selected)
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _bootstrap import ROOT
from sklearn.linear_model import LinearRegression

from leaf_health.config import get_dataset
from leaf_health.models.data import HIGH_VARIANCE_STD, feature_columns, load_dev_frame, xy
from leaf_health.models.metrics import flatten, regression_metrics, stratified_metrics
from leaf_health.preprocessing.io import load_working_rgb
from leaf_health.preprocessing.segmentation import overlay, segment_leaf

OUT = ROOT / "reports" / "phase3_spad"
SEED = 20261124


def val_pred(key: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"val_predictions_{key}.csv")


def fusion(tab: str, cnn: str, va: pd.DataFrame):
    oof_t = pd.read_csv(OUT / f"oof_train_{tab}.csv")
    oof_c = pd.read_csv(OUT / f"oof_train_{cnn}.csv")
    o = oof_t.merge(oof_c[["id", "oof_pred"]], on="id", suffixes=("_tab", "_cnn"), validate="1:1")
    ws = np.round(np.arange(0, 1.0001, 0.05), 2)
    mae = [np.mean(np.abs(w * o.oof_pred_tab + (1 - w) * o.oof_pred_cnn - o.y_true)) for w in ws]
    w = float(ws[int(np.argmin(mae))])
    meta = LinearRegression(positive=True).fit(o[["oof_pred_tab", "oof_pred_cnn"]], o.y_true)
    v = val_pred(tab).merge(val_pred("cnn_resnet18_fixed_epoch")[["id", "y_pred"]], on="id", suffixes=("_tab", "_cnn"))
    v = v.set_index("id").loc[va.id].reset_index()
    out = {}
    for key, pred, info in [
        (f"blend_{tab}+cnn", w * v.y_pred_tab + (1 - w) * v.y_pred_cnn, {"w_tabular": w, "oof_mae": float(min(mae))}),
        (f"stack_ridge_{tab}+cnn", meta.predict(v[["y_pred_tab", "y_pred_cnn"]].rename(
            columns={"y_pred_tab": "oof_pred_tab", "y_pred_cnn": "oof_pred_cnn"})),
         {"coef_tab": float(meta.coef_[0]), "coef_cnn": float(meta.coef_[1]), "intercept": float(meta.intercept_)})]:
        pd.DataFrame({"id": v.id, "y_true": v.y_true, "y_pred": np.asarray(pred), "spad_reading_std": v.spad_reading_std}) \
            .to_csv(OUT / f"val_predictions_{key}.csv", index=False)
        out[key] = info
    return out


def scatter_plots(keys: list[str], tag: str):
    fig, ax = plt.subplots(len(keys), 3, figsize=(15, 4.3 * len(keys)), squeeze=False)
    for r, k in enumerate(keys):
        p = val_pred(k)
        res = p.y_pred - p.y_true
        hv = p.spad_reading_std > HIGH_VARIANCE_STD
        m = regression_metrics(p.y_true, p.y_pred)
        a = ax[r, 0]
        a.scatter(p.y_true[~hv], p.y_pred[~hv], s=18, alpha=.75, label="low-variance leaf")
        a.scatter(p.y_true[hv], p.y_pred[hv], s=40, marker="^", color="#d1495b", label=f"high-variance (std>{HIGH_VARIANCE_STD})")
        a.plot([0, 75], [0, 75], "k--", lw=1)
        a.set(xlim=(0, 75), ylim=(0, 75), xlabel="measured SPAD (mean of 5)", ylabel="predicted SPAD",
              title=f"{k}\nval MAE {m['mae']:.2f}  RMSE {m['rmse']:.2f}  R² {m['r2']:.3f}")
        a.legend(fontsize=8)
        a = ax[r, 1]
        a.scatter(p.y_pred, res, s=18, alpha=.75, c=np.where(hv, "#d1495b", "#4a6fa5"))
        a.axhline(0, color="k", lw=1)
        a.set(xlabel="predicted SPAD", ylabel="residual (pred − true)", title="Residuals vs prediction")
        a = ax[r, 2]
        a.scatter(p.spad_reading_std, res.abs(), s=18, alpha=.75, c=np.where(hv, "#d1495b", "#4a6fa5"))
        a.axvline(HIGH_VARIANCE_STD, color="k", ls=":", lw=1)
        rho = pd.Series(p.spad_reading_std).corr(res.abs(), method="spearman")
        a.set(xlabel="within-leaf SPAD std (5 readings)", ylabel="|residual|", title=f"|Residual| vs reading std (Spearman ρ={rho:.2f})")
    fig.tight_layout(); fig.savefig(OUT / f"val_diagnostics_{tag}.png", dpi=110); plt.close(fig)


def worst_sheet(key: str, n: int = 10):
    p = val_pred(key).assign(abs_res=lambda d: (d.y_pred - d.y_true).abs()).nlargest(n, "abs_res")
    img_dir = get_dataset("coffee").path("images_dir")
    tiles = []
    for r in p.itertuples():
        rgb = load_working_rgb(img_dir / f"{r.id}.jpg")
        m = segment_leaf(rgb).mask
        t = np.hstack([cv2.resize(rgb, (384, 288), interpolation=cv2.INTER_AREA),
                       cv2.resize(overlay(rgb, m), (384, 288), interpolation=cv2.INTER_AREA)])
        bar = np.full((30, t.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"{r.id}  true {r.y_true:.1f}  pred {r.y_pred:.1f}  resid {r.y_pred - r.y_true:+.1f}  "
                         f"reading std {r.spad_reading_std:.1f}", (6, 21), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, t, np.full((8, t.shape[1], 3), 255, np.uint8)]))
    rows = [np.hstack([tiles[i], np.full((tiles[i].shape[0], 16, 3), 255, np.uint8),
                       tiles[i + 1] if i + 1 < len(tiles) else np.full_like(tiles[i], 255)]) for i in range(0, len(tiles), 2)]
    cv2.imwrite(str(OUT / f"worst10_val_{key}.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    p.to_csv(OUT / f"worst10_val_{key}.csv", index=False)


def permutation_importance_val(tab: str, va: pd.DataFrame):
    model = joblib.load(ROOT / "models" / f"tabular_{tab}.joblib")
    X, y = xy(va)
    cols = feature_columns()
    rng = np.random.default_rng(SEED)
    base = np.mean(np.abs(model.predict(X) - y))
    reps = 30

    def drop(idx):
        out = []
        for _ in range(reps):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[:, idx] = X[perm][:, idx]  # permute the whole group jointly (same row permutation)
            out.append(np.mean(np.abs(model.predict(Xp) - y)) - base)
        return float(np.mean(out)), float(np.std(out))

    single = pd.DataFrame([(c, *drop([j])) for j, c in enumerate(cols)], columns=["feature", "mae_increase_mean", "mae_increase_std"])
    single = single.sort_values("mae_increase_mean", ascending=False)
    single.to_csv(OUT / f"permutation_importance_val_{tab}.csv", index=False)
    fams = {"rgb_*": "rgb_", "hsv_*": "hsv_", "lab_*": "lab_", "glcm_* (texture)": "glcm_",
            "lab_a_* only": "lab_a_", "lab_b_* only": "lab_b_", "lab_L_* only": "lab_L_", "hsv_H_* only": "hsv_H_",
            "all colour (rgb+hsv+lab)": ("rgb_", "hsv_", "lab_")}
    grp = pd.DataFrame([(name, *drop([j for j, c in enumerate(cols) if c.startswith(pre)]),
                         sum(c.startswith(pre) for c in cols)) for name, pre in fams.items()],
                       columns=["feature_group", "mae_increase_mean", "mae_increase_std", "n_features"])
    grp.to_csv(OUT / f"permutation_importance_groups_val_{tab}.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    t = single.head(15)[::-1]
    ax[0].barh(t.feature, t.mae_increase_mean, xerr=t.mae_increase_std, color="#4a6fa5")
    ax[0].set(xlabel="val MAE increase when permuted (SPAD)", title=f"Top-15 single features ({tab}, val, 30 repeats)")
    g = grp[::-1]
    ax[1].barh(g.feature_group, g.mae_increase_mean, xerr=g.mae_increase_std, color="#3a7d44")
    ax[1].set(xlabel="val MAE increase when group permuted jointly", title="Feature-group importance")
    fig.tight_layout(); fig.savefig(OUT / f"permutation_importance_val_{tab}.png", dpi=110); plt.close(fig)
    return base, single.head(10), grp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--best", default=None)
    args = ap.parse_args()
    df = load_dev_frame()
    va = df[df.split == "val"].reset_index(drop=True)

    tab = pd.read_csv(OUT / "tabular_comparison.csv")
    abl = pd.read_csv(OUT / "ablation_results.csv")
    abl = abl.assign(model=abl.model + "__" + abl.variant)
    frames = [tab, abl.drop(columns=["variant"]).rename(columns={"cv_mae_mean_vs_fit_target": "cv_mae_mean"})]
    fusion_info = {}
    has_cnn = (OUT / "cnn_comparison.csv").exists()
    if has_cnn:
        frames.append(pd.read_csv(OUT / "cnn_comparison.csv"))
        top_tab = tab[tab.model != "dummy_mean"].sort_values("cv_mae_mean").model.head(2).tolist()
        svr = "svr_rbf"
        for t in dict.fromkeys(top_tab + [svr]):
            fusion_info.update(fusion(t, "cnn_resnet18", va))
        for key, info in fusion_info.items():
            p = val_pred(key)
            frames.append(pd.DataFrame([{"model": key, "variant": "fusion (weights fit on train OOF)",
                                         **flatten(stratified_metrics(p.y_true, p.y_pred, p.spad_reading_std)),
                                         "selection": json.dumps(info)}]))
    comp = pd.concat(frames, ignore_index=True)
    keep = ["model", "variant", "selection", "cv_mae_mean", "cv_mae_std", "cv_rmse_mean", "cv_rmse_std", "cv_r2_mean",
            "cv_r2_std", "val_n", "val_mae", "val_rmse", "val_r2", "val_max_error", "val_bias",
            "val_low_var_n", "val_low_var_mae", "val_low_var_rmse", "val_high_var_n", "val_high_var_mae", "val_high_var_rmse"]
    comp = comp[[c for c in keep if c in comp.columns]]
    comp.to_csv(OUT / "model_comparison_val.csv", index=False)
    (OUT / "fusion_meta.json").write_text(json.dumps(fusion_info, indent=2))

    eligible = comp[~comp.model.str.contains("best_val_ckpt|dummy|__")]
    best = args.best or eligible.sort_values("val_mae").model.iloc[0]
    diag = list(dict.fromkeys([best, "svr_rbf", "extra_trees"] + (["cnn_resnet18_fixed_epoch"] if has_cnn else [])))
    scatter_plots(diag, "top_models")
    for k in diag:
        worst_sheet(k)
    pi_base, pi_top, pi_grp = permutation_importance_val("svr_rbf", va)
    if "extra_trees" in diag:
        permutation_importance_val("extra_trees", va)

    pd.set_option("display.width", 220)
    print(comp[["model", "cv_mae_mean", "val_mae", "val_rmse", "val_r2", "val_max_error", "val_low_var_mae",
                "val_high_var_mae"]].round(3).to_string(index=False))
    print("fusion:", json.dumps(fusion_info, indent=1))
    print("auto-best (non-optimistic):", best)
    print("SVR perm-importance base val MAE", round(pi_base, 3)); print(pi_top.round(3).to_string(index=False))
    print(pi_grp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
