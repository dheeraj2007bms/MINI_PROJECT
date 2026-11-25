"""Phase 4A: calibrate the SigLIP real-vs-fake margin threshold on TRAIN coffee leaves only.

One-class calibration: genuine leaves are the only labelled class available (no physical fake
leaves exist in the dataset), so the threshold is set to the 1st percentile of
real_vs_fake_margin over the 298 train leaves, using exactly the deployed path
(working image -> Grounding DINO primary box -> padded crop -> SigLIP). Val is NOT used here
(it is the held-out evaluation set for scripts/phase4a_eval_gate.py); test is never touched.

Usage: .venv/bin/python scripts/phase4a_calibrate_validator.py
Outputs: reports/phase4_validation/validator_calibration_train.{json,csv}
"""

from __future__ import annotations

import json
import time

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from _bootstrap import ROOT

from leaf_health.config import get_dataset
from leaf_health.models.data import load_dev_frame
from leaf_health.validation import leaf_detector as D
from leaf_health.validation import leaf_validator as V

OUT = ROOT / "reports" / "phase4_validation"
PERCENTILE = 1.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = load_dev_frame()
    tr = dev[dev.split == "train"].reset_index(drop=True)
    assert len(tr) == 298 and set(tr.split) == {"train"}
    img_dir = get_dataset("coffee").path("images_dir")
    rows, t0 = [], time.time()
    for i, r in enumerate(tr.itertuples()):
        rgb = D.as_rgb(img_dir / f"{r.id}.jpg")
        det = D.detect_leaf(rgb)
        row = {"id": r.id, "spad_mean_computed": r.spad_mean_computed, "leaf_detected": det["leaf_detected"],
               "primary_score": det["primary_score"], "box_area_fraction": det["box_area_fraction"]}
        if det["leaf_detected"]:
            L = V.prompt_logits(D.crop_detected_leaf(rgb, det["primary_box"]))
            row |= {f"logit_{c}": float(l) for c, l in zip(V.CATEGORIES, L)}
            row["margin"] = float(L[0] - L[1])
            row["stage1_winner"] = V.decide(L, {"fake_margin_threshold": -np.inf})["stage1_winner"]
        rows.append(row)
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/298  {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "validator_calibration_train.csv", index=False)
    m = df.margin.dropna().to_numpy()
    thr = float(np.round(np.percentile(m, PERCENTILE), 4))
    rho = float(df.dropna(subset=["margin"])[["margin", "spad_mean_computed"]].corr(method="spearman").iloc[0, 1])
    argmax_real = df.dropna(subset=["margin"]).apply(
        lambda x: int(np.argmax([x[f"logit_{c}"] for c in V.CATEGORIES])) == 0, axis=1)
    summary = {
        "split": "train", "n": int(len(df)), "n_detected": int(df.leaf_detected.sum()),
        "percentile": PERCENTILE, "fake_margin_threshold": thr,
        "train_false_reject_at_threshold": float((m < thr).mean()),
        "margin_quantiles": {q: float(np.percentile(m, q)) for q in (0, 1, 5, 25, 50, 75, 95, 100)},
        "spearman_margin_vs_spad": rho,
        "stage1_winner_counts": df.stage1_winner.value_counts().to_dict(),
        "plain_argmax_accept_rate_train": float(argmax_real.mean()),
        "prompts": V.PROMPTS, "detector": {"model_id": D.MODEL_ID, "prompt": D.DEFAULT_PROMPT,
                                           "box_threshold": D.BOX_THRESHOLD, "text_threshold": D.TEXT_THRESHOLD},
        "validator_model_id": V.MODEL_ID, "seconds": round(time.time() - t0, 1),
        "note": "one-class calibration on genuine leaves; fake-leaf rejection power UNVERIFIED_PENDING_CUSTOM_SAMPLES",
    }
    (OUT / "validator_calibration_train.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
