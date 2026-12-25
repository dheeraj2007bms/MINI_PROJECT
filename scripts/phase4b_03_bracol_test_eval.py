"""Phase 4B step 2.4: ONE-TIME evaluation of the frozen BRACOL classifier on the locked BRACOL test split.

    PYTHONPATH=src .venv/bin/python scripts/phase4b_03_bracol_test_eval.py

The ONLY code that unlocks the BRACOL test split (get_bracol_split("test", allow_bracol_test=True)).
Before unlocking it verifies the checkpoint, split manifest and train-id hashes recorded in
models/bracol_health_candidate.json. Thresholds are the VAL-tuned ones stored in the checkpoint - nothing
is fitted or tuned here. Refuses to run a second time. Inference on CPU (deterministic).
Never touches the coffee SPAD test split.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from leaf_health.data import bracol as B  # noqa: E402
from leaf_health.health import dataset as HD  # noqa: E402
from leaf_health.health import predict as P  # noqa: E402
from leaf_health.health import train as T  # noqa: E402

REPORTS = ROOT / "reports" / "phase4b_health"
OUT = REPORTS / "test_metrics.json"
N_BOOT = 2000


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main() -> int:
    if OUT.exists():
        print(f"REFUSING: {OUT.relative_to(ROOT)} exists - the BRACOL test set was already evaluated once.", file=sys.stderr)
        return 2
    cand = P.candidate()
    checks = {
        "checkpoint_sha256": sha_file(P.CKPT_PATH) == cand["checkpoint_sha256"],
        "split_manifest_sha256": B.manifest_sha256() == cand["bracol_split_manifest_sha256"],
        "train_ids_sha256": hashlib.sha256(",".join(sorted(B.get_bracol_split("train").leaf_id, key=int)).encode()).hexdigest()
        == cand["train_ids_sha256"],
        "candidate_not_yet_tested": cand["test_evaluated"] is False,
    }
    if not all(checks.values()):
        print(f"REFUSING: integrity check failed {checks}", file=sys.stderr)
        return 3

    te = B.get_bracol_split("test", allow_bracol_test=True)      # <- the single, deliberate unlock
    ycols = [f"y_{k}" for k in B.LABELS]
    y = te[ycols].to_numpy(np.float32)
    x = HD.cache_images([B.image_path(r) for _, r in te.iterrows()])
    model, thr = P._load("cpu")
    prob = T.predict_proba(model, x, "cpu")

    m_t, m_05 = T.multilabel_metrics(y, prob, thr), T.multilabel_metrics(y, prob, 0.5)
    rng = np.random.default_rng(20261125)
    boot = {"macro_f1": [], "weighted_f1": [], "macro_balanced_accuracy": []}
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if (y[idx].sum(0) == 0).any():
            continue
        mb = T.multilabel_metrics(y[idx], prob[idx], thr)
        for k in boot:
            boot[k].append(mb[k])
    ci = {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] for k, v in boot.items()}
    tr = B.get_bracol_split("train")
    baselines = T.dummy_baselines(tr[ycols].to_numpy(np.float32), y, T.HPARAMS["seed"])
    T.plot_confusions(y, prob, thr, f"BRACOL TEST (n={len(y)}, one-time) — val-tuned thresholds", REPORTS / "confusion_matrix_test.png")

    pred = pd.DataFrame(prob, columns=[f"p_{k}" for k in B.LABELS])
    pred.insert(0, "leaf_id", te.leaf_id.values)
    for j, k in enumerate(B.LABELS):
        pred[f"y_{k}"] = y[:, j].astype(int)
        pred[f"pred_{k}"] = (prob[:, j] >= thr[j]).astype(int)
    pred.to_csv(REPORTS / "test_predictions.csv", index=False)

    OUT.write_text(json.dumps({
        "split": "test", "one_time": True, "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_id": cand["model_id"], "device": "cpu", "thresholds": dict(zip(B.LABELS, thr)),
        "integrity_checks": checks,
        "sha256": {"checkpoint": cand["checkpoint_sha256"], "candidate_json": sha_file(P.CANDIDATE_PATH),
                   "split_manifest": B.manifest_sha256()},
        "metrics_at_val_tuned_thresholds": m_t, "metrics_at_0.5": m_05,
        "bootstrap_ci95": ci, "bootstrap_resamples_used": len(boot["macro_f1"]),
        "dummy_baselines_fitted_on_train": {k: {kk: v[kk] for kk in ("macro_f1", "weighted_f1", "macro_balanced_accuracy")}
                                           for k, v in baselines.items()},
    }, indent=2) + "\n")
    print(json.dumps({"macro_f1": m_t["macro_f1"], "weighted_f1": m_t["weighted_f1"],
                      "macro_balanced_accuracy": m_t["macro_balanced_accuracy"], "macro_auroc": m_t["macro_auroc"],
                      "ci95": ci, "per_label_f1": {k: m_t["per_label"][k]["f1"] for k in B.LABELS}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
