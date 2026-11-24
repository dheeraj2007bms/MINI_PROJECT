"""Leakage-free, SPAD-stratified, deterministic splits + locked test set."""

import json

import numpy as np
import pandas as pd
import pytest

from leaf_health.data.splits import (META_PATH, SPLITS, TestSetLockedError, get_split_ids, load_split_manifest,
                                     make_splits, manifest_sha256)


def _toy(n=200, seed=1, dup_pairs=10):
    rng = np.random.default_rng(seed)
    ids = [f"cof_{i}" for i in range(1, n + 1)]
    groups = list(ids)
    for k in range(dup_pairs):  # make some 2-leaf groups
        groups[2 * k + 1] = groups[2 * k]
    return pd.DataFrame({"id": ids, "dup_group": groups, "spad_mean_computed": rng.uniform(5, 70, n)})


# ---------- unit tests (synthetic) ----------

def test_deterministic_same_seed():
    a, b = make_splits(_toy(), seed=7), make_splits(_toy(), seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_changes_assignment():
    a, b = make_splits(_toy(), seed=7), make_splits(_toy(), seed=8)
    assert (a.split != b.split).any()


def test_input_row_order_does_not_matter():
    df = _toy()
    a = make_splits(df, seed=7).set_index("id").split
    b = make_splits(df.sample(frac=1, random_state=3), seed=7).set_index("id").split
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index())


def test_groups_never_straddle_splits():
    out = make_splits(_toy(dup_pairs=30))
    assert (out.groupby("dup_group").split.nunique() == 1).all()


def test_fractions_close_to_target():
    out = make_splits(_toy(n=400, dup_pairs=0))
    frac = out.split.value_counts(normalize=True)
    assert abs(frac["train"] - .70) < .01 and abs(frac["val"] - .15) < .01 and abs(frac["test"] - .15) < .01


def test_every_spad_bin_in_every_split():
    out = make_splits(_toy(n=400, dup_pairs=0))
    ct = pd.crosstab(out.spad_bin, out.split)
    assert (ct[list(SPLITS)] > 0).all().all()


# ---------- integration tests (real manifest) ----------

@pytest.fixture(scope="module")
def manifest():
    return load_split_manifest()


def test_manifest_columns(manifest):
    assert {"id", "split", "spad_mean_computed", "spad_reading_std", "health_label_raw", "dup_group", "locked"} <= set(manifest.columns)


def test_manifest_covers_all_425_once(manifest):
    assert len(manifest) == 425 and manifest.id.is_unique
    assert set(manifest.split) == set(SPLITS)


def test_zero_id_overlap_between_splits(manifest):
    sets = {s: set(manifest.id[manifest.split == s]) for s in SPLITS}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    assert sets["train"] | sets["val"] | sets["test"] == set(manifest.id)


def test_duplicate_groups_do_not_straddle(manifest):
    assert (manifest.groupby("dup_group").split.nunique() == 1).all()
    pair = manifest.set_index("id").loc[["cof_271", "cof_291"]]
    assert pair.dup_group.nunique() == 1 and pair.split.nunique() == 1


def test_split_sizes_match_70_15_15(manifest):
    frac = manifest.split.value_counts(normalize=True)
    for s, f in {"train": .70, "val": .15, "test": .15}.items():
        assert abs(frac[s] - f) < 0.01, (s, frac[s])


def test_spad_balanced_per_decile(manifest):
    ct = pd.crosstab(manifest.spad_bin, manifest.split)
    assert len(ct) == 10
    for s, f in {"val": .15, "test": .15}.items():
        expected = ct.sum(axis=1) * f
        assert ((ct[s] - expected).abs() <= 1.5).all(), ct


def test_spad_distributions_similar(manifest):
    from scipy.stats import ks_2samp
    tr = manifest.spad_mean_computed[manifest.split == "train"]
    for s in ("val", "test"):
        x = manifest.spad_mean_computed[manifest.split == s]
        assert ks_2samp(tr, x).pvalue > 0.5
        assert abs(x.median() - tr.median()) < 3.0
        assert x.min() < 15 and x.max() > 65  # full SPAD range covered


@pytest.mark.dataset
def test_manifest_values_match_source_records(manifest):
    from leaf_health.data.coffee import load_coffee_records
    rec = load_coffee_records().set_index("id")
    m = manifest.set_index("id").loc[rec.index]
    assert np.allclose(m.spad_mean_computed, rec.spad_mean_computed, atol=1e-5)
    assert np.allclose(m.spad_reading_std, rec.spad_reading_std, atol=1e-5)
    assert (m.health_label_raw == rec.health_label_raw).all()


def test_test_split_is_locked(manifest):
    assert manifest.locked.eq(manifest.split.eq("test")).all()
    with pytest.raises(TestSetLockedError):
        get_split_ids("test")
    assert len(get_split_ids("test", allow_test=True)) == (manifest.split == "test").sum()
    assert len(get_split_ids("train")) == (manifest.split == "train").sum()


def test_manifest_hash_matches_lock():
    meta = json.loads(META_PATH.read_text())
    assert meta["test_locked"] is True
    assert manifest_sha256() == meta["manifest_sha256"]


@pytest.mark.dataset
def test_split_regeneration_is_byte_identical(tmp_path):
    """Re-running the split from source data reproduces the locked manifest exactly."""
    from leaf_health.config import PROJECT_ROOT
    from leaf_health.data.coffee import load_coffee_records
    rec = load_coffee_records()
    groups = pd.read_csv(PROJECT_ROOT / "reports/phase2_audit/near_duplicate_groups.csv")[["id", "dup_group"]]
    df = rec[["id", "spad_mean_computed", "spad_reading_std", "health_label_raw"]].merge(groups, on="id")
    out = make_splits(df)
    cols = ["id", "dup_group", "split", "spad_bin", "spad_mean_computed", "spad_reading_std", "health_label_raw", "locked"]
    p = tmp_path / "s.csv"
    out[cols].to_csv(p, index=False, float_format="%.6f")
    assert manifest_sha256(p) == json.loads(META_PATH.read_text())["manifest_sha256"]
