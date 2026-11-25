"""Phase 3B: ONE-TIME locked test evaluation of the single frozen candidate (svr_rbf).

This is the ONLY place in the project that unlocks the test split. It does not fit, refit or
tune anything: the frozen pipeline from models/spad_candidate.json is loaded and applied once.

Steps
  1. Integrity: split-manifest hash lock, candidate metadata <-> joblib artefact (train-only fit
     on 298 leaves, train_ids_sha256, split_manifest_sha256), and bit-exact reproduction of the
     Phase 3A val predictions (proves the artefact is the model that was reviewed).
  2. Unlock the 63 test leaves; predict via (a) the precomputed Phase 2 feature table and
     (b) end-to-end predict_spad() on the raw images; check parity; collect QC flags.
  3. Metrics (overall, stratified, 5,000-resample bootstrap CIs), CV/val/test comparison.
  4. Diagnostics plot + worst-10 sheet.

Refuses to run if the test outputs already exist (one-time evaluation).
Usage: .venv/bin/python scripts/phase3b_test_eval.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone

import _bootstrap  # noqa: F401
import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _bootstrap import ROOT

from leaf_health.config import get_dataset
from leaf_health.data.splits import META_PATH, MANIFEST_PATH, get_split_ids, load_split_manifest, manifest_sha256
from leaf_health.models.data import FEATURES_PATH, HIGH_VARIANCE_STD, TARGET, feature_columns, load_dev_frame, xy
from leaf_health.models.metrics import regression_metrics, stratified_metrics
from leaf_health.models.predict import DEFAULT_META, predict_spad
from leaf_health.preprocessing.io import load_working_rgb
from leaf_health.preprocessing.segmentation import overlay, segment_leaf

KEY = "svr_rbf"
OUT = ROOT / "reports" / "phase3_spad"
METRICS_JSON = OUT / f"test_metrics_{KEY}.json"
PRED_CSV = OUT / f"test_predictions_{KEY}.csv"
SEED = 20261124
N_BOOT = 5000
PARITY_ATOL = 1e-3  # predict_spad rounds its output to 3 decimals; feature CSV stores ~8 significant digits
HIGH_SPAD = 60.0


def sha256_file(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(cond: bool, msg: str, log: list):
    log.append({"check": msg, "passed": bool(cond)})
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        raise SystemExit(f"integrity check failed: {msg}")


# ---------------------------------------------------------------- step 1
def integrity() -> tuple[dict, object, list]:
    log: list = []
    lock = json.loads(META_PATH.read_text())
    mhash = manifest_sha256()
    check(mhash == lock["manifest_sha256"], "coffee_splits.csv sha256 matches coffee_splits.meta.json lock", log)

    cand = json.loads(DEFAULT_META.read_text())
    check(cand["name"] == KEY and cand.get("frozen_candidate_for_phase3B") is True, "spad_candidate.json is the frozen svr_rbf", log)
    check(cand["artifact"] == f"models/tabular_{KEY}.joblib", "candidate artefact path is models/tabular_svr_rbf.joblib", log)
    check(cand["split_manifest_sha256"] == mhash, "candidate split_manifest_sha256 matches current manifest", log)
    check(cand["target"] == TARGET and cand["n_train"] == 298, "candidate target/n_train = spad_mean_computed/298", log)

    dev = load_dev_frame()
    tr = dev[dev.split == "train"].reset_index(drop=True)
    va = dev[dev.split == "val"].reset_index(drop=True)
    check(cand["train_ids_sha256"] == hashlib.sha256(",".join(tr.id).encode()).hexdigest(), "candidate train_ids_sha256 matches the 298 train ids", log)
    check(cand["feature_names"] == feature_columns(), "candidate feature_names == Phase 2 feature columns (103)", log)

    art = ROOT / cand["artifact"]
    pipe = joblib.load(art)
    check(repr(pipe) == cand["estimator"], "joblib pipeline repr == candidate 'estimator'", log)
    gp = pipe.get_params()
    check(all(gp[k] == v for k, v in cand["hyperparameters"].items()), "joblib hyperparameters == candidate hyperparameters", log)
    sc = pipe.named_steps["scaler"]
    Xtr, _ = xy(tr)
    check(sc.n_samples_seen_ == 298 and np.allclose(sc.mean_, Xtr.mean(axis=0)), "scaler fit on exactly the 298 train rows", log)
    check(np.allclose(cand["train_feature_min"], Xtr.min(axis=0)) and np.allclose(cand["train_feature_max"], Xtr.max(axis=0)),
          "candidate train feature ranges == train-only min/max", log)

    ref = pd.read_csv(OUT / f"val_predictions_{KEY}.csv").set_index("id").loc[va.id]
    Xva, _ = xy(va)
    check(np.allclose(pipe.predict(Xva), ref.y_pred.to_numpy(), rtol=0, atol=1e-9),
          "frozen artefact reproduces Phase 3A val predictions (atol 1e-9)", log)

    hashes = {"tabular_svr_rbf.joblib": sha256_file(art), "spad_candidate.json": sha256_file(DEFAULT_META),
              "coffee_splits.csv": mhash, "coffee_features.csv": sha256_file(FEATURES_PATH)}
    return {"checks": log, "sha256": hashes, "candidate": cand, "dev_train": tr, "dev_val": va}, pipe, log


# ---------------------------------------------------------------- step 2
def predict_test(pipe, cand, train_ids, val_ids) -> pd.DataFrame:
    test_ids = get_split_ids("test", allow_test=True)  # <-- the single, deliberate unlock
    assert len(test_ids) == 63 == len(set(test_ids)), len(test_ids)
    assert not (set(test_ids) & (set(train_ids) | set(val_ids))), "test overlaps dev"

    man = load_split_manifest().set_index("id").loc[test_ids]
    feats = pd.read_csv(FEATURES_PATH).set_index("id").loc[test_ids]
    assert (feats.split == "test").all() and (man.split == "test").all()
    X = feats[cand["feature_names"]].to_numpy(np.float64)
    y_table = pipe.predict(X)

    img_dir = get_dataset("coffee").path("images_dir")
    rows = []
    t0 = time.time()
    for i, tid in enumerate(test_ids):
        r = predict_spad(img_dir / f"{tid}.jpg")
        qc = r["qc"]
        rows.append({"id": tid, "y_pred_e2e": r["spad"], "e2e_ok": r["ok"],
                     "segmentation_failure": qc["segmentation_failure"],
                     "segmentation_flags": ";".join(qc["segmentation_flags"]),
                     "mask_coverage": qc["mask_coverage"],
                     "n_features_out_of_train_range": qc.get("n_features_out_of_train_range"),
                     "features_out_of_train_range": ";".join(qc.get("features_out_of_train_range", [])),
                     "prediction_outside_train_target_range": qc.get("prediction_outside_train_target_range")})
        if (i + 1) % 16 == 0:
            print(f"  e2e {i + 1}/63  {time.time() - t0:.0f}s")
    e2e = pd.DataFrame(rows)
    df = pd.DataFrame({"id": test_ids, "dup_group": man.dup_group.to_numpy(),
                       "y_true": man[TARGET].to_numpy(np.float64), "y_pred": y_table,
                       "spad_reading_std": man.spad_reading_std.to_numpy(np.float64)}).merge(e2e, on="id", validate="1:1")
    df["residual"] = df.y_pred - df.y_true
    df["abs_residual"] = df.residual.abs()
    df["parity_abs_diff"] = (df.y_pred_e2e - df.y_pred).abs()
    df["high_variance"] = df.spad_reading_std > HIGH_VARIANCE_STD
    return df


# ---------------------------------------------------------------- step 3
def bootstrap(y, p, n=N_BOOT, seed=SEED) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n, len(y)))
    yt, yp = y[idx], p[idx]
    err = yp - yt
    mae = np.abs(err).mean(1)
    rmse = np.sqrt((err ** 2).mean(1))
    r2 = 1 - (err ** 2).sum(1) / ((yt - yt.mean(1, keepdims=True)) ** 2).sum(1)
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
    return {"n_resamples": n, "seed": seed, "method": "percentile, leaf-level resampling with replacement",
            "mae_ci95": ci(mae), "rmse_ci95": ci(rmse), "r2_ci95": ci(r2)}


def bands(d: pd.DataFrame) -> list[dict]:
    out = []
    for lo, hi in [(0, 20), (20, 40), (40, 60), (60, 100)]:
        s = d[(d.y_true >= lo) & (d.y_true < hi)]
        r = s.y_pred - s.y_true
        out.append({"band": f"[{lo},{hi})", "n": int(len(s)),
                    "mae": float(r.abs().mean()) if len(s) else None, "bias": float(r.mean()) if len(s) else None})
    return out


def compression(d: pd.DataFrame) -> dict:
    hi = d[d.y_true > HIGH_SPAD]
    slope, intercept = np.polyfit(d.y_true, d.y_pred, 1)
    return {"n_true_above_60": int(len(hi)),
            "bias_true_above_60": float((hi.y_pred - hi.y_true).mean()) if len(hi) else None,
            "mae_true_above_60": float((hi.y_pred - hi.y_true).abs().mean()) if len(hi) else None,
            "max_pred": float(d.y_pred.max()), "max_true": float(d.y_true.max()),
            "ols_pred_on_true_slope": float(slope), "ols_intercept": float(intercept),
            "spearman_absres_vs_reading_std": float(d.y_true.sub(d.y_pred).abs().corr(d.spad_reading_std, method="spearman")),
            "by_true_band": bands(d)}


def comparison_table(test_m: dict, cand: dict) -> pd.DataFrame:
    cv = pd.read_csv(OUT / "tabular_comparison.csv").set_index("model").loc[KEY]
    vm = cand["validation_metrics"]
    rows = [
        {"evaluation": "train 5-fold GroupKFold CV (mean ± std over folds)", "n": 298,
         "mae": cv.cv_mae_mean, "mae_sd": cv.cv_mae_std, "rmse": cv.cv_rmse_mean, "rmse_sd": cv.cv_rmse_std,
         "r2": cv.cv_r2_mean, "r2_sd": cv.cv_r2_std, "max_error": None, "bias": None},
        {"evaluation": "val (selection set; mildly optimistic)", "n": int(vm["val_n"]), "mae": vm["val_mae"],
         "rmse": vm["val_rmse"], "r2": vm["val_r2"], "max_error": vm["val_max_error"], "bias": vm["val_bias"]},
        {"evaluation": "LOCKED TEST (one-time)", "n": test_m["n"], "mae": test_m["mae"], "rmse": test_m["rmse"],
         "r2": test_m["r2"], "max_error": test_m["max_error"], "bias": test_m["bias"]},
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- step 4
def diagnostics(d: pd.DataFrame, m: dict):
    hv = d.high_variance.to_numpy()
    c = np.where(hv, "#d1495b", "#4a6fa5")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    a = ax[0]
    a.scatter(d.y_true[~hv], d.y_pred[~hv], s=20, alpha=.8, color="#4a6fa5", label="low-variance leaf")
    a.scatter(d.y_true[hv], d.y_pred[hv], s=42, marker="^", color="#d1495b", label=f"high-variance (std>{HIGH_VARIANCE_STD})")
    a.plot([0, 75], [0, 75], "k--", lw=1)
    a.axvline(HIGH_SPAD, color="grey", ls=":", lw=1)
    a.set(xlim=(0, 75), ylim=(0, 75), xlabel="measured SPAD (mean of 5)", ylabel="predicted SPAD",
          title=f"svr_rbf — LOCKED TEST (n={m['n']})\nMAE {m['mae']:.2f}  RMSE {m['rmse']:.2f}  R² {m['r2']:.3f}")
    a.legend(fontsize=8, loc="upper left")
    a = ax[1]
    a.scatter(d.y_pred, d.residual, s=20, alpha=.8, c=c)
    a.axhline(0, color="k", lw=1)
    a.set(xlabel="predicted SPAD", ylabel="residual (pred − true)", title="Residuals vs prediction (test)")
    a = ax[2]
    a.scatter(d.spad_reading_std, d.abs_residual, s=20, alpha=.8, c=c)
    a.axvline(HIGH_VARIANCE_STD, color="k", ls=":", lw=1)
    rho = d.spad_reading_std.corr(d.abs_residual, method="spearman")
    a.set(xlabel="within-leaf SPAD std (5 readings)", ylabel="|residual|", title=f"|Residual| vs reading std (Spearman ρ={rho:.2f})")
    fig.tight_layout()
    fig.savefig(OUT / f"test_diagnostics_{KEY}.png", dpi=110)
    plt.close(fig)


def worst_sheet(d: pd.DataFrame, n: int = 10):
    p = d.nlargest(n, "abs_residual")
    img_dir = get_dataset("coffee").path("images_dir")
    tiles = []
    for r in p.itertuples():
        rgb = load_working_rgb(img_dir / f"{r.id}.jpg")
        mask = segment_leaf(rgb).mask
        t = np.hstack([cv2.resize(rgb, (384, 288), interpolation=cv2.INTER_AREA),
                       cv2.resize(overlay(rgb, mask), (384, 288), interpolation=cv2.INTER_AREA)])
        bar = np.full((48, t.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"{r.id}  true {r.y_true:.1f}  pred {r.y_pred:.1f}  resid {r.residual:+.1f}  std {r.spad_reading_std:.1f}",
                    (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1, cv2.LINE_AA)
        flags = [f for f in [r.segmentation_flags or None,
                             f"{r.n_features_out_of_train_range} feat OOR" if r.n_features_out_of_train_range else None,
                             "pred outside train range" if r.prediction_outside_train_target_range else None] if f]
        cv2.putText(bar, "QC: " + (", ".join(flags) if flags else "none"), (6, 41), cv2.FONT_HERSHEY_SIMPLEX, .5,
                    (160, 0, 0) if flags else (90, 90, 90), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, t, np.full((8, t.shape[1], 3), 255, np.uint8)]))
    rows = [np.hstack([tiles[i], np.full((tiles[i].shape[0], 16, 3), 255, np.uint8),
                       tiles[i + 1] if i + 1 < len(tiles) else np.full_like(tiles[i], 255)]) for i in range(0, len(tiles), 2)]
    cv2.imwrite(str(OUT / f"worst10_test_{KEY}.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    cols = ["id", "y_true", "y_pred", "residual", "abs_residual", "spad_reading_std", "high_variance", "segmentation_flags",
            "mask_coverage", "n_features_out_of_train_range", "features_out_of_train_range", "prediction_outside_train_target_range"]
    p[cols].to_csv(OUT / f"worst10_test_{KEY}.csv", index=False)


def main():
    if METRICS_JSON.exists() or PRED_CSV.exists():
        sys.exit(f"refusing to re-run: one-time test outputs already exist ({METRICS_JSON.name}). "
                 "The locked test evaluation is performed exactly once.")
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    info, pipe, log = integrity()
    cand, tr, va = info["candidate"], info["dev_train"], info["dev_val"]

    print("Unlocking test split (one-time) ...")
    d = predict_test(pipe, cand, tr.id, va.id)

    seg_fail = int(d.segmentation_failure.sum())
    parity_ok = bool((~d.segmentation_failure).all() and d.parity_abs_diff.max() <= PARITY_ATOL)
    print(f"parity max |table - e2e| = {d.parity_abs_diff.max():.2e}  (atol {PARITY_ATOL})  ok={parity_ok}")

    strat = stratified_metrics(d.y_true, d.y_pred, d.spad_reading_std)
    boot = bootstrap(d.y_true.to_numpy(), d.y_pred.to_numpy())
    comp = comparison_table(strat["overall"], cand)
    comp.to_csv(OUT / f"test_vs_cv_val_{KEY}.csv", index=False)
    val_pred = pd.read_csv(OUT / f"val_predictions_{KEY}.csv")

    qc = {"n_images": int(len(d)), "segmentation_failure": seg_fail,
          "images_with_nonblocking_segmentation_flags": int((d.segmentation_flags != "").sum()),
          "segmentation_flag_counts": pd.Series([f for s in d.segmentation_flags for f in s.split(";") if f]).value_counts().to_dict(),
          "images_with_features_out_of_train_range": int((d.n_features_out_of_train_range > 0).sum()),
          "n_features_out_of_train_range_max": int(d.n_features_out_of_train_range.max()),
          "prediction_outside_train_target_range": int(d.prediction_outside_train_target_range.sum()),
          "test_true_outside_train_target_range": int(((d.y_true < cand["train_target_range"][0]) | (d.y_true > cand["train_target_range"][1])).sum())}

    out = {
        "phase": "3B", "model": KEY, "evaluation": "one-time locked test evaluation; model frozen before test unlock; no refit/tuning",
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "artifact": cand["artifact"], "sha256": info["sha256"], "integrity_checks": log,
        "split_manifest": str(MANIFEST_PATH.relative_to(ROOT)), "n_test": int(len(d)),
        "target": TARGET, "high_variance_threshold_std": HIGH_VARIANCE_STD,
        "test_metrics": strat, "bootstrap_ci95": boot,
        "parity": {"atol": PARITY_ATOL, "max_abs_diff": float(d.parity_abs_diff.max()),
                   "mean_abs_diff": float(d.parity_abs_diff.mean()), "all_within_tol": parity_ok,
                   "e2e_metrics": regression_metrics(d.y_true, d.y_pred_e2e) if seg_fail == 0 else None},
        "qc": qc,
        "high_spad_compression": {"test": compression(d), "val_reference": compression(val_pred)},
        "comparison": comp.to_dict(orient="records"),
    }
    diagnostics(d, strat["overall"])
    worst_sheet(d)
    METRICS_JSON.write_text(json.dumps(out, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    d.to_csv(PRED_CSV, index=False)
    print(json.dumps({"overall": strat["overall"], "ci95": {k: v for k, v in boot.items() if k.endswith("ci95")},
                      "low_var": strat["low_var"], "high_var": strat["high_var"], "qc": qc}, indent=1))
    print(comp.to_string())
    print("wrote", METRICS_JSON, PRED_CSV, sep="\n  ")


if __name__ == "__main__":
    main()
