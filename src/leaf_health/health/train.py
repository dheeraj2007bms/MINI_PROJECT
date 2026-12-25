"""Training / evaluation utilities for the BRACOL multi-label stress classifier (torchvision EfficientNet-B0)."""

from __future__ import annotations

import copy
import random
import time

import numpy as np

from leaf_health.data.bracol import LABELS, NO_SYMPTOM

HPARAMS = {"epochs": 20, "batch_size": 8, "lr": 3e-4, "weight_decay": 1e-4, "warmup_epochs": 1,
           "early_stop_patience": 6, "pos_weight": "sqrt(neg/pos) per label from TRAIN", "selection": "val macro-F1 @ 0.5",
           "seed": 20261125}


def seed_everything(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(device: str | None = None) -> str:
    import torch
    if device:
        return device
    return "mps" if torch.backends.mps.is_available() else "cpu"


def build_model(pretrained: bool = True):
    import torch.nn as nn
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
    m = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(LABELS))
    return m


# ---------------------------------------------------------------- metrics

def multilabel_metrics(y_true: np.ndarray, prob: np.ndarray, thresholds) -> dict:
    """Per-label + aggregate metrics. ``no_annotated_symptom`` is evaluated as a derived outcome
    (true: no labels; predicted: no label above threshold)."""
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score, hamming_loss,
                                 precision_score, recall_score, roc_auc_score)
    y_true = np.asarray(y_true).astype(int)
    thr = np.asarray(thresholds, float).reshape(1, -1) * np.ones((1, len(LABELS)))
    pred = (prob >= thr).astype(int)
    per = {}
    for j, k in enumerate(LABELS):
        t, p = y_true[:, j], pred[:, j]
        per[k] = {"support": int(t.sum()), "precision": float(precision_score(t, p, zero_division=0)),
                  "recall": float(recall_score(t, p, zero_division=0)), "f1": float(f1_score(t, p, zero_division=0)),
                  "balanced_accuracy": float(balanced_accuracy_score(t, p)),
                  "auroc": float(roc_auc_score(t, prob[:, j])) if 0 < t.sum() < len(t) else None,
                  "average_precision": float(average_precision_score(t, prob[:, j])) if t.sum() else None,
                  "threshold": float(thr[0, j])}
    t0, p0 = (y_true.sum(1) == 0).astype(int), (pred.sum(1) == 0).astype(int)
    derived = {"support": int(t0.sum()), "precision": float(precision_score(t0, p0, zero_division=0)),
               "recall": float(recall_score(t0, p0, zero_division=0)), "f1": float(f1_score(t0, p0, zero_division=0)),
               "balanced_accuracy": float(balanced_accuracy_score(t0, p0))}
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
        "micro_f1": float(f1_score(y_true, pred, average="micro", zero_division=0)),
        "macro_balanced_accuracy": float(np.mean([per[k]["balanced_accuracy"] for k in LABELS])),
        "subset_accuracy": float((pred == y_true).all(1).mean()),
        "hamming_loss": float(hamming_loss(y_true, pred)),
        "macro_auroc": float(np.mean([per[k]["auroc"] for k in LABELS if per[k]["auroc"] is not None])),
        "per_label": per,
        f"derived_{NO_SYMPTOM}": derived,
    }


def dummy_baselines(y_train: np.ndarray, y_eval: np.ndarray, seed: int) -> dict:
    """sklearn DummyClassifier (multi-output) fitted on TRAIN labels only, scored on the eval labels."""
    from sklearn.dummy import DummyClassifier
    out = {}
    X_tr, X_ev = np.zeros((len(y_train), 1)), np.zeros((len(y_eval), 1))
    for strategy in ("most_frequent", "stratified", "uniform"):
        clf = DummyClassifier(strategy=strategy, random_state=seed).fit(X_tr, y_train)
        pred = np.asarray(clf.predict(X_ev)).astype(float)
        m = multilabel_metrics(y_eval, pred, 0.5)
        m.pop("macro_auroc")
        for k in LABELS:
            m["per_label"][k]["auroc"] = m["per_label"][k]["average_precision"] = None
        out[strategy] = m
    return out


def tune_thresholds(y: np.ndarray, prob: np.ndarray, grid=np.round(np.arange(0.05, 0.951, 0.05), 2)) -> list[float]:
    """Per-label threshold maximising F1 on the given (VALIDATION) set; ties -> closest to 0.5."""
    from sklearn.metrics import f1_score
    out = []
    for j in range(len(LABELS)):
        scores = [(f1_score(y[:, j], prob[:, j] >= t, zero_division=0), -abs(t - 0.5), t) for t in grid]
        out.append(float(max(scores)[2]))
    return out


# ---------------------------------------------------------------- loops

def predict_proba(model, images: np.ndarray, device: str, batch_size: int = 16) -> np.ndarray:
    import torch
    from leaf_health.health.dataset import CachedLeafDataset
    ds = CachedLeafDataset(images, np.zeros((len(images), len(LABELS)), np.float32), train=False)
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(ds), batch_size):
            x = torch.stack([ds[i][0] for i in range(s, min(s + batch_size, len(ds)))]).to(device)
            out.append(torch.sigmoid(model(x)).float().cpu().numpy())
    return np.concatenate(out)


def train_model(train_images, y_train, val_images, y_val, *, device: str, hp: dict = HPARAMS, log=print):
    """Fine-tune on TRAIN; after each epoch score VAL macro-F1 @0.5; return the best state + history."""
    import torch
    from torch.utils.data import DataLoader
    from leaf_health.health.dataset import CachedLeafDataset
    seed_everything(hp["seed"])
    model = build_model(pretrained=True).to(device)
    pos = y_train.sum(0)
    pos_weight = torch.tensor(np.sqrt((len(y_train) - pos) / np.maximum(pos, 1)), dtype=torch.float32, device=device)
    crit = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    g = torch.Generator().manual_seed(hp["seed"])
    dl = DataLoader(CachedLeafDataset(train_images, y_train, train=True), batch_size=hp["batch_size"],
                    shuffle=True, generator=g, num_workers=0, drop_last=True)
    steps_per_epoch, total = len(dl), hp["epochs"] * len(dl)
    warm = hp["warmup_epochs"] * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    best = {"macro_f1": -1.0, "epoch": None, "state": None}
    history, bad = [], 0
    for ep in range(1, hp["epochs"] + 1):
        model.train()
        t0, losses = time.time(), []
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        prob = predict_proba(model, val_images, device)
        m = multilabel_metrics(y_val, prob, 0.5)
        rec = {"epoch": ep, "train_loss": float(np.mean(losses)), "val_macro_f1": m["macro_f1"],
               "val_weighted_f1": m["weighted_f1"], "val_macro_auroc": m["macro_auroc"], "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        log(rec)
        if m["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": m["macro_f1"], "epoch": ep,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= hp["early_stop_patience"]:
                log(f"early stop at epoch {ep} (best epoch {best['epoch']})")
                break
    model.load_state_dict(best["state"])
    return model, best, history


def plot_confusions(y_true: np.ndarray, prob: np.ndarray, thresholds, title: str, path) -> None:
    """One 2x2 confusion matrix per label + the derived no_annotated_symptom outcome."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    pred = (prob >= np.asarray(thresholds).reshape(1, -1)).astype(int)
    cols = [*LABELS, NO_SYMPTOM]
    fig, axes = plt.subplots(1, len(cols), figsize=(3.1 * len(cols), 3.3))
    for ax, name in zip(axes, cols):
        if name == NO_SYMPTOM:
            t, p = (y_true.sum(1) == 0).astype(int), (pred.sum(1) == 0).astype(int)
        else:
            j = LABELS.index(name)
            t, p = y_true[:, j].astype(int), pred[:, j]
        cm = confusion_matrix(t, p, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black", fontsize=11)
        ax.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax.set_yticks([0, 1], ["true 0", "true 1"])
        ax.set_title(name.replace("_", " "), fontsize=10)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def state_dict_copy(model):
    return copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
