"""Phase 4B step 2: DummyClassifier baselines + EfficientNet-B0 fine-tuning on BRACOL TRAIN, selected on VAL.

    PYTHONPATH=src .venv/bin/python scripts/phase4b_02_train_bracol.py [--device mps] [--epochs 20]
    (smoke run, nothing written to models/:  --smoke --out-dir <scratch dir>)

Reads only BRACOL train + val (the BRACOL test split stays locked; the coffee SPAD data is never opened).
Outputs: models/bracol_health_best.pt (git-ignored), models/bracol_health_candidate.json (tracked),
reports/phase4b_health/{val_metrics.json, baseline_val_metrics.json, training_history.csv, confusion_matrix_val.png}.
Refuses to run once the one-time BRACOL test evaluation exists (the model is frozen after test).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from leaf_health.data import bracol as B  # noqa: E402
from leaf_health.health import MODEL_ID  # noqa: E402
from leaf_health.health import dataset as HD  # noqa: E402
from leaf_health.health import train as T  # noqa: E402

REPORTS = ROOT / "reports" / "phase4b_health"
CKPT = ROOT / "models" / "bracol_health_best.pt"
CANDIDATE = ROOT / "models" / "bracol_health_candidate.json"


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=T.HPARAMS["epochs"])
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch, write only to --out-dir")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)

    if (REPORTS / "test_metrics.json").exists() and not a.smoke:
        print("REFUSING: the one-time BRACOL test evaluation already exists; the model is frozen.", file=sys.stderr)
        return 2
    out_reports = Path(a.out_dir) if a.out_dir else REPORTS
    ckpt_path = out_reports / "smoke.pt" if a.smoke else CKPT
    cand_path = out_reports / "smoke_candidate.json" if a.smoke else CANDIDATE
    out_reports.mkdir(parents=True, exist_ok=True)

    device = T.resolve_device(a.device)
    hp = dict(T.HPARAMS, epochs=1 if a.smoke else a.epochs)
    tr, va = B.get_bracol_split("train"), B.get_bracol_split("val")
    if a.smoke:
        tr, va = tr.head(48), va.head(32)
    ycols = [f"y_{k}" for k in B.LABELS]
    y_tr, y_va = tr[ycols].to_numpy(np.float32), va[ycols].to_numpy(np.float32)
    t0 = time.time()
    x_tr = HD.cache_images([B.image_path(r) for _, r in tr.iterrows()])
    x_va = HD.cache_images([B.image_path(r) for _, r in va.iterrows()])
    print(f"cached {len(x_tr)} train + {len(x_va)} val images in {time.time() - t0:.0f}s; device={device}")

    baselines = T.dummy_baselines(y_tr, y_va, hp["seed"])
    (out_reports / "baseline_val_metrics.json").write_text(json.dumps(
        {"split": "val", "fitted_on": "train labels only", "baselines": baselines}, indent=2) + "\n")
    print({k: round(v["macro_f1"], 4) for k, v in baselines.items()})

    model, best, history = T.train_model(x_tr, y_tr, x_va, y_va, device=device, hp=hp)
    pd.DataFrame(history).to_csv(out_reports / "training_history.csv", index=False)

    prob_va = T.predict_proba(model, x_va, device)
    thr = T.tune_thresholds(y_va, prob_va)
    m05, mt = T.multilabel_metrics(y_va, prob_va, 0.5), T.multilabel_metrics(y_va, prob_va, thr)
    T.plot_confusions(y_va, prob_va, thr, f"BRACOL VAL (n={len(y_va)}) — val-tuned thresholds", out_reports / "confusion_matrix_val.png")

    import torch
    import torchvision
    torch.save({"model_id": MODEL_ID, "arch": "torchvision.efficientnet_b0", "labels": list(B.LABELS),
                "thresholds": thr, "cache_hw": HD.CACHE_HW, "input_hw": HD.INPUT_HW,
                "state_dict": best["state"]}, ckpt_path)
    train_ids = ",".join(sorted(tr.leaf_id, key=int))
    val_ids = ",".join(sorted(va.leaf_id, key=int))
    cand = {
        "model_id": MODEL_ID, "created": date.today().isoformat(),
        "task": "multi-label image classification of Arabica coffee leaf biotic stress (BRACOL)",
        "architecture": "torchvision efficientnet_b0, ImageNet weights (EfficientNet_B0_Weights.IMAGENET1K_V1), new 4-way linear head",
        "labels": list(B.LABELS), "remedy_keys": B.REMEDY_KEYS,
        "derived_outcome_when_no_label": B.NO_SYMPTOM,
        "decision_thresholds": dict(zip(B.LABELS, thr)), "threshold_source": "per-label F1-optimal on BRACOL VAL (grid 0.05-0.95)",
        "preprocessing": {"portrait": "rotate 90° to landscape", "aspect": "pad to 2:1 with median border colour",
                          "cache_hw": HD.CACHE_HW, "input_hw": HD.INPUT_HW, "normalise": "ImageNet mean/std",
                          "train_augmentation": "RandomResizedCrop(scale 0.8-1, ratio 1.8-2.2), h/v flips, rotation ±10°; NO colour jitter"},
        "hyperparameters": hp, "device": device, "best_epoch": best["epoch"], "epochs_run": len(history),
        "checkpoint": ckpt_path.name, "checkpoint_sha256": sha_file(ckpt_path),
        "bracol_split_manifest_sha256": B.manifest_sha256(), "train_ids_sha256": hashlib.sha256(train_ids.encode()).hexdigest(),
        "val_ids_sha256": hashlib.sha256(val_ids.encode()).hexdigest(), "n_train": len(tr), "n_val": len(va),
        "val_metrics_at_0.5": {k: m05[k] for k in ("macro_f1", "weighted_f1", "macro_balanced_accuracy", "macro_auroc")},
        "val_metrics_at_tuned_thresholds": {k: mt[k] for k in ("macro_f1", "weighted_f1", "macro_balanced_accuracy", "macro_auroc")},
        "baseline_val_macro_f1": {k: v["macro_f1"] for k, v in baselines.items()},
        "test_evaluated": False,
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__, "python": platform.python_version()},
        "determinism_note": "Seeds fixed (python/numpy/torch, DataLoader generator). MPS kernels are not bit-deterministic; "
                            "re-training can differ slightly. Inference on CPU is deterministic.",
    }
    cand_path.write_text(json.dumps(cand, indent=2) + "\n")
    (out_reports / "val_metrics.json").write_text(json.dumps(
        {"split": "val", "model_id": MODEL_ID, "best_epoch": best["epoch"], "selection": hp["selection"],
         "metrics_at_0.5": m05, "metrics_at_val_tuned_thresholds": mt,
         "note": "Thresholds were tuned on this same VAL set, so tuned-threshold VAL metrics are optimistic; "
                 "the locked TEST evaluation is the unbiased estimate."}, indent=2) + "\n")
    print(json.dumps({"best_epoch": best["epoch"], "val@0.5": cand["val_metrics_at_0.5"],
                      "val@tuned": cand["val_metrics_at_tuned_thresholds"], "thresholds": thr}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
