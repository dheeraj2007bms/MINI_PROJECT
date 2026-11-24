"""Deterministic, leakage-free, SPAD-stratified train/val/test splitting.

- Unit of assignment = duplicate GROUP (from content-based near-duplicate detection), so a
  physical leaf that may appear under two ids can never straddle splits.
- Stratification: groups are binned into SPAD quantile bins (on group-mean SPAD); each bin is
  shuffled with a seeded RNG and apportioned 70/15/15 with a largest-remainder scheme that
  also hits the global targets as closely as possible.
- The TEST split is LOCKED: ``get_split_ids("test")`` raises unless ``allow_test=True`` is
  passed explicitly. Only the final evaluation step may do that.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from leaf_health.config import PROJECT_ROOT

SPLITS = ("train", "val", "test")
DEFAULT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
DEFAULT_SEED = 20261124
DEFAULT_N_BINS = 10
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "coffee_splits.csv"
META_PATH = PROJECT_ROOT / "data" / "processed" / "coffee_splits.meta.json"


class TestSetLockedError(PermissionError):
    """Raised when code tries to read the locked test split without explicit permission."""

    __test__ = False  # name starts with "Test"; tell pytest it is not a test class


def _apportion(bin_sizes: list[int], fractions: dict[str, float]) -> list[dict[str, int]]:
    """Per-bin counts per split. Each bin sums to its size; global totals track the targets."""
    assigned = {s: 0 for s in SPLITS}
    seen = 0
    out = []
    for n in bin_sizes:
        seen += n
        exact = {s: n * fractions[s] for s in SPLITS}
        cnt = {s: int(np.floor(exact[s])) for s in SPLITS}
        for _ in range(n - sum(cnt.values())):
            # give the leftover unit to the split furthest behind its CUMULATIVE expected count
            # (seen-so-far x fraction), tie-broken by fractional remainder, then fixed split order
            s = max(SPLITS, key=lambda s: (seen * fractions[s] - assigned[s] - cnt[s],
                                           exact[s] - np.floor(exact[s]), -SPLITS.index(s)))
            cnt[s] += 1
        for s in SPLITS:
            assigned[s] += cnt[s]
        out.append(cnt)
    return out


def make_splits(df: pd.DataFrame, *, group_col: str = "dup_group", spad_col: str = "spad_mean_computed",
                fractions: dict[str, float] = DEFAULT_FRACTIONS, n_bins: int = DEFAULT_N_BINS,
                seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Return ``df`` with added ``spad_bin`` and ``split`` columns. Pure function of inputs + seed."""
    if abs(sum(fractions.values()) - 1) > 1e-9:
        raise ValueError("fractions must sum to 1")
    df = df.sort_values("id", key=lambda s: s.str.extract(r"(\d+)$", expand=False).astype(int)).reset_index(drop=True)
    groups = df.groupby(group_col, sort=True)[spad_col].mean().rename("g_spad").reset_index()
    # rank first so ties can't create uneven bins; qcut on ranks gives equal-frequency bins
    groups["spad_bin"] = pd.qcut(groups.g_spad.rank(method="first"), n_bins, labels=False)
    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}
    per_bin = [g for _, g in groups.groupby("spad_bin", sort=True)]
    counts = _apportion([len(g) for g in per_bin], fractions)
    for g, cnt in zip(per_bin, counts):
        order = g[group_col].to_numpy()[rng.permutation(len(g))]
        labels = ["test"] * cnt["test"] + ["val"] * cnt["val"] + ["train"] * cnt["train"]
        assignment.update(zip(order, labels))
    out = df.merge(groups[[group_col, "spad_bin"]], on=group_col, how="left")
    out["split"] = out[group_col].map(assignment)
    out["locked"] = out.split.eq("test")
    return out


def manifest_sha256(path: Path = MANIFEST_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_split_manifest(path: Path = MANIFEST_PATH, verify: bool = True) -> pd.DataFrame:
    """Load the manifest; if ``verify``, check it is byte-identical to what was locked in the meta file."""
    if verify and META_PATH.exists() and Path(path) == MANIFEST_PATH:
        meta = json.loads(META_PATH.read_text())
        if manifest_sha256(path) != meta["manifest_sha256"]:
            raise RuntimeError("coffee_splits.csv changed since it was locked (sha256 mismatch)")
    return pd.read_csv(path)


def get_split_ids(split: str, *, allow_test: bool = False, path: Path = MANIFEST_PATH) -> list[str]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if split == "test" and not allow_test:
        raise TestSetLockedError("The test split is LOCKED for final evaluation only. "
                                 "Pass allow_test=True only in the final evaluation step.")
    m = load_split_manifest(path)
    return m.loc[m.split == split, "id"].tolist()
