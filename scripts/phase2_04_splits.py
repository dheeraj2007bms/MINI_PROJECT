"""Phase 2 / Step 3: leakage-free, SPAD-stratified 70/15/15 split with a locked test set.

Inputs: coffee records + reports/phase2_audit/near_duplicate_groups.csv (SIFT-based groups).
Outputs:
  data/processed/coffee_splits.csv          id, dup_group, split, spad_bin, spad_mean_computed,
                                            spad_reading_std, health_label_raw, locked
  data/processed/coffee_splits.meta.json    seed, fractions, bins, counts, sha256 lock
  reports/phase2_audit/split_balance.csv, split_spad_distribution.png
"""

from __future__ import annotations

import json

import _bootstrap  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _bootstrap import AUDIT_DIR
from scipy.stats import ks_2samp

from leaf_health.data.coffee import load_coffee_records
from leaf_health.data.splits import (DEFAULT_FRACTIONS, DEFAULT_N_BINS, DEFAULT_SEED, MANIFEST_PATH, META_PATH,
                                     SPLITS, make_splits, manifest_sha256)


def main():
    rec = load_coffee_records()
    groups = pd.read_csv(AUDIT_DIR / "near_duplicate_groups.csv")[["id", "dup_group"]]
    df = rec[["id", "spad_mean_computed", "spad_reading_std", "health_label_raw"]].merge(groups, on="id", validate="1:1")
    assert len(df) == 425

    out = make_splits(df, seed=DEFAULT_SEED)
    cols = ["id", "dup_group", "split", "spad_bin", "spad_mean_computed", "spad_reading_std", "health_label_raw", "locked"]
    out[cols].to_csv(MANIFEST_PATH, index=False, float_format="%.6f")

    bal = []
    for s in SPLITS:
        x = out[out.split == s]
        bal.append({"split": s, "n_leaves": len(x), "pct": round(100 * len(x) / len(out), 2),
                    "n_groups": x.dup_group.nunique(),
                    "spad_min": x.spad_mean_computed.min(), "spad_q25": x.spad_mean_computed.quantile(.25),
                    "spad_median": x.spad_mean_computed.median(), "spad_mean": x.spad_mean_computed.mean(),
                    "spad_q75": x.spad_mean_computed.quantile(.75), "spad_max": x.spad_mean_computed.max(),
                    "spad_std": x.spad_mean_computed.std(), "reading_std_mean": x.spad_reading_std.mean(),
                    "raw_code_0": int((x.health_label_raw == 0).sum()), "raw_code_1": int((x.health_label_raw == 1).sum()),
                    "ks_vs_train_p": np.nan if s == "train" else
                    ks_2samp(x.spad_mean_computed, out[out.split == "train"].spad_mean_computed).pvalue})
    bal = pd.DataFrame(bal).round(3)
    bal.to_csv(AUDIT_DIR / "split_balance.csv", index=False)
    per_bin = pd.crosstab(out.spad_bin, out.split)[list(SPLITS)]
    per_bin.to_csv(AUDIT_DIR / "split_counts_per_spad_bin.csv")

    meta = {
        "seed": DEFAULT_SEED, "fractions": DEFAULT_FRACTIONS, "n_spad_bins": DEFAULT_N_BINS,
        "grouping": "dup_group from SIFT+RANSAC near-duplicate detection (reports/phase2_audit/near_duplicate_groups.csv)",
        "stratification": "equal-frequency bins of group-mean spad_mean_computed",
        "counts": out.split.value_counts().reindex(SPLITS).to_dict(),
        "test_locked": True,
        "test_policy": "TEST SPLIT IS LOCKED. Do not use for training, tuning, feature selection, model selection "
                       "or EDA. Access only via get_split_ids('test', allow_test=True) in the final evaluation.",
        "manifest_sha256": manifest_sha256(MANIFEST_PATH),
        "created": "2026-11-24",
    }
    META_PATH.write_text(json.dumps(meta, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    colors = {"train": "#3a7d44", "val": "#4a6fa5", "test": "#d1495b"}
    for s in SPLITS:
        v = np.sort(out[out.split == s].spad_mean_computed)
        ax[0].step(v, np.arange(1, len(v) + 1) / len(v), where="post", label=f"{s} (n={len(v)})", color=colors[s])
    ax[0].set(title="SPAD ECDF per split", xlabel="SPAD (mean of 5)", ylabel="cumulative fraction"); ax[0].legend()
    ax[1].boxplot([out[out.split == s].spad_mean_computed for s in SPLITS], tick_labels=list(SPLITS))
    ax[1].set(title="SPAD per split", ylabel="SPAD")
    fig.tight_layout(); fig.savefig(AUDIT_DIR / "split_spad_distribution.png", dpi=120); plt.close(fig)

    print(bal.to_string(index=False)); print(per_bin.to_string()); print(json.dumps(meta, indent=1))
    print("cof_271/cof_291 split:", out.set_index("id").loc[["cof_271", "cof_291"], "split"].tolist())


if __name__ == "__main__":
    main()
