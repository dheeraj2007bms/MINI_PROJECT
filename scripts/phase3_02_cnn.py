"""Phase 3A / Step 4: ResNet18 image-to-SPAD (TRAIN/VAL only).

Protocol (val never influences the recommended model):
 1. Leaf crops are built for train+val ids only (cached in data/interim/cnn_crops_224.npz).
 2. 5-fold GroupKFold on TRAIN (identical folds to the tabular models). Each fold trains for
    T epochs; held-out-fold predictions are recorded every epoch -> OOF matrix (n_train x T).
 3. E* = epoch minimising OOF MAE across all train leaves (selected on TRAIN only).
 4. Final model: train on all TRAIN leaves for T epochs (same seed/config), val scored every
    epoch for learning curves only. Reported:
      - "cnn_resnet18_fixed_epoch"   : snapshot at E*  (val is an unbiased estimate)
      - "cnn_resnet18_best_val_ckpt" : epoch with lowest val MAE (val used for selection ->
                                        its val score is OPTIMISTIC; reported for transparency)
Outputs: reports/phase3_spad/cnn_*.csv/json/png, models/cnn_resnet18_*.pt
"""

from __future__ import annotations

import json
import time

import _bootstrap  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from _bootstrap import ROOT

from leaf_health.config import get_dataset
from leaf_health.models.cnn import IMG_SIZE, TrainConfig, leaf_crop, train_model
from leaf_health.models.data import load_dev_frame
from leaf_health.models.metrics import flatten, stratified_metrics
from leaf_health.models.tabular import group_kfold
from leaf_health.preprocessing.io import load_working_rgb
from leaf_health.preprocessing.segmentation import segment_leaf

OUT = ROOT / "reports" / "phase3_spad"
MODELS = ROOT / "models"
CACHE = ROOT / "data" / "interim" / f"cnn_crops_{IMG_SIZE}.npz"
EPOCHS = 30


def build_crops(df: pd.DataFrame) -> np.ndarray:
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=False)
        if list(z["ids"]) == df.id.tolist():
            return z["imgs"]
    assert set(df.split) <= {"train", "val"}
    img_dir = get_dataset("coffee").path("images_dir")
    imgs = np.stack([leaf_crop(rgb := load_working_rgb(img_dir / f"{i}.jpg"), segment_leaf(rgb).mask) for i in df.id])
    np.savez_compressed(CACHE, ids=np.array(df.id.tolist()), imgs=imgs)
    return imgs


def main():
    t_all = time.time()
    df = load_dev_frame()
    imgs = build_crops(df)
    tr_m, va_m = (df.split == "train").to_numpy(), (df.split == "val").to_numpy()
    tr, va = df[tr_m].reset_index(drop=True), df[va_m].reset_index(drop=True)
    Xtr, Xva = imgs[tr_m], imgs[va_m]
    ytr, yva = tr.spad_mean_computed.to_numpy(), va.spad_mean_computed.to_numpy()
    g = tr.dup_group.to_numpy()
    print(f"train {len(tr)}  val {len(va)}  crops {imgs.shape}", flush=True)

    # ---- 1) 5-fold CV on TRAIN ----
    oof = np.full((len(tr), EPOCHS), np.nan)
    fold_of = np.full(len(tr), -1)
    fold_hist = []
    for k, (a, b) in enumerate(group_kfold().split(np.zeros(len(tr)), ytr, g)):
        t0 = time.time()
        print(f"fold {k}: train {len(a)} held-out {len(b)}", flush=True)
        cfg = TrainConfig(epochs=EPOCHS)
        _, hist, _, _ = train_model(Xtr[a], ytr[a], cfg, eval_sets={"fold": (Xtr[b], ytr[b])}, log=lambda s: None)
        for h in hist:
            oof[b, h["epoch"] - 1] = h["fold_pred"]
            fold_hist.append({"fold": k, "epoch": h["epoch"], "train_loss": h["train_loss"],
                              "fold_mae": h["fold_mae"], "fold_rmse": h["fold_rmse"]})
        fold_of[b] = k
        print(f"  fold {k} done in {time.time()-t0:.0f}s; last-epoch held-out MAE {hist[-1]['fold_mae']:.2f}, "
              f"best {min(h['fold_mae'] for h in hist):.2f}", flush=True)
    assert not np.isnan(oof).any()
    fold_hist = pd.DataFrame(fold_hist)
    fold_hist.to_csv(OUT / "cnn_cv_fold_curves.csv", index=False)
    oof_mae = np.abs(oof - ytr[:, None]).mean(axis=0)
    e_star = int(np.argmin(oof_mae)) + 1
    per_fold = fold_hist[fold_hist.epoch == e_star]
    cv = {"mae": (float(per_fold.fold_mae.mean()), float(per_fold.fold_mae.std(ddof=1))),
          "rmse": (float(per_fold.fold_rmse.mean()), float(per_fold.fold_rmse.std(ddof=1)))}
    r2_folds = []
    for k in range(5):
        m = fold_of == k
        yk, pk = ytr[m], oof[m, e_star - 1]
        r2_folds.append(1 - ((yk - pk) ** 2).sum() / ((yk - yk.mean()) ** 2).sum())
    cv["r2"] = (float(np.mean(r2_folds)), float(np.std(r2_folds, ddof=1)))
    pd.DataFrame({"id": tr.id, "y_true": ytr, "oof_pred": oof[:, e_star - 1], "fold": fold_of}) \
        .to_csv(OUT / "oof_train_cnn_resnet18.csv", index=False)
    print(f"E* = {e_star} (OOF MAE {oof_mae[e_star-1]:.2f}); CV {cv}", flush=True)

    # ---- 2) final model on all TRAIN ----
    cfg = TrainConfig(epochs=EPOCHS, snapshot_epochs=list(range(1, EPOCHS + 1)))
    t0 = time.time()
    _, hist, snaps, stats = train_model(Xtr, ytr, cfg, eval_sets={"val": (Xva, yva)})
    best_val_epoch = int(np.argmin([h["val_mae"] for h in hist])) + 1
    curves = pd.DataFrame([{k: v for k, v in h.items() if not k.endswith("_pred")} for h in hist])
    curves["cv_oof_mae"] = oof_mae
    curves.to_csv(OUT / "cnn_learning_curves.csv", index=False)

    rows, meta_models = [], {}
    for tag, ep, note in [("cnn_resnet18_fixed_epoch", e_star, "epoch chosen by TRAIN 5-fold CV; val unbiased"),
                          ("cnn_resnet18_best_val_ckpt", best_val_epoch, "epoch chosen on VAL MAE; val score optimistic")]:
        pred = hist[ep - 1]["val_pred"]
        strat = stratified_metrics(yva, pred, va.spad_reading_std)
        torch.save(snaps[ep], MODELS / f"{tag}.pt")
        pd.DataFrame({"id": va.id, "y_true": yva, "y_pred": pred, "spad_reading_std": va.spad_reading_std}) \
            .to_csv(OUT / f"val_predictions_{tag}.csv", index=False)
        rows.append({"model": tag, "variant": "unweighted_mean_target", "epoch": ep, "selection": note,
                     "cv_mae_mean": cv["mae"][0], "cv_mae_std": cv["mae"][1], "cv_rmse_mean": cv["rmse"][0],
                     "cv_rmse_std": cv["rmse"][1], "cv_r2_mean": cv["r2"][0], "cv_r2_std": cv["r2"][1], **flatten(strat)})
        meta_models[tag] = {"epoch": ep, "selection": note, "val": strat}
        print(f"{tag}: epoch {ep}  VAL MAE {strat['overall']['mae']:.2f} RMSE {strat['overall']['rmse']:.2f} "
              f"R2 {strat['overall']['r2']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "cnn_comparison.csv", index=False)

    meta = {"train_config": cfg.to_dict() | {"snapshot_epochs": "all"}, "target_stats_train_only": stats,
            "img_size": IMG_SIZE, "epochs_T": EPOCHS, "e_star_train_cv": e_star, "best_val_epoch": best_val_epoch,
            "cv": cv, "weights": "torchvision ResNet18_Weights.IMAGENET1K_V1 (downloaded from download.pytorch.org)",
            "models": meta_models, "final_fit_seconds": round(time.time() - t0, 1),
            "total_seconds": round(time.time() - t_all, 1), "torch": torch.__version__}
    (OUT / "cnn_meta.json").write_text(json.dumps(meta, indent=2, default=float))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    ax[0].plot(curves.epoch, curves.train_loss, label="train loss (SmoothL1, standardised)")
    ax[0].set(xlabel="epoch", ylabel="loss", title="CNN training loss (all train)"); ax[0].legend()
    for k in range(5):
        f = fold_hist[fold_hist.fold == k]
        ax[1].plot(f.epoch, f.fold_mae, color="grey", alpha=.35, lw=1, label="CV held-out fold" if k == 0 else None)
    ax[1].plot(curves.epoch, oof_mae, color="k", lw=2, label="CV OOF MAE (train)")
    ax[1].plot(curves.epoch, curves.val_mae, color="#d1495b", lw=2, label="val MAE (final model)")
    ax[1].axvline(e_star, color="k", ls="--", label=f"E*={e_star} (train CV)")
    ax[1].axvline(best_val_epoch, color="#d1495b", ls=":", label=f"best val epoch={best_val_epoch}")
    ax[1].set(xlabel="epoch", ylabel="MAE (SPAD)", title="CNN learning curves"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "cnn_learning_curves.png", dpi=120); plt.close(fig)
    print(f"total {time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
