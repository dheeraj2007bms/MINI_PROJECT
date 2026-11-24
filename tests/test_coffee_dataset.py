"""Coffee image <-> SPAD record integrity.

These tests only read recorded measurements. No model is trained and nothing is predicted.
"""

import numpy as np
import pandas as pd
import pytest

from leaf_health.config import get_dataset
from leaf_health.data.coffee import AVG_TOLERANCE, DatasetIntegrityError, load_coffee_records

READINGS = ["SPAD_1", "SPAD_2", "SPAD_3", "SPAD_4", "SPAD_5"]


@pytest.fixture(scope="module")
def records():
    return load_coffee_records()


# ---------- tests against the real dataset ----------


@pytest.mark.dataset
def test_all_425_images_matched_one_to_one(records):
    assert len(records) == 425
    assert records["id"].is_unique
    assert records["image_path"].notna().all()
    assert records["image_path"].map(lambda p: p.is_file()).all()
    assert records["image_path"].map(str).is_unique


@pytest.mark.dataset
def test_each_record_maps_to_its_own_filename(records):
    stems = records["image_path"].map(lambda p: p.stem)
    assert (stems == records["id"]).all()


@pytest.mark.dataset
def test_ids_follow_cof_n_pattern_and_cover_1_to_425(records):
    assert records["id"].str.fullmatch(r"cof_\d+").all()
    nums = sorted(int(i.split("_")[1]) for i in records["id"])
    assert nums == list(range(1, 426))


@pytest.mark.dataset
def test_five_numeric_spad_readings_per_leaf(records):
    block = records[READINGS]
    assert block.shape == (425, 5)
    assert np.isfinite(block.to_numpy()).all()


@pytest.mark.dataset
def test_recorded_average_equals_mean_of_five(records):
    diff = (records["spad_avg_recorded"] - records[READINGS].mean(axis=1)).abs()
    assert (diff <= AVG_TOLERANCE).all(), diff.max()
    assert np.allclose(records["spad_mean_computed"], records["spad_avg_recorded"], atol=AVG_TOLERANCE)


@pytest.mark.dataset
def test_spad_values_within_physical_range(records):
    # SPAD meters (e.g. Konica Minolta SPAD-502) report roughly -9.9..199.9;
    # leaf values outside 0..100 would indicate a data-entry error.
    vals = records[READINGS + ["spad_avg_recorded"]].to_numpy()
    assert vals.min() >= 0
    assert vals.max() <= 100


@pytest.mark.dataset
def test_health_label_kept_raw_and_flagged_unverified(records):
    assert set(records["health_label_raw"].unique()) <= {0, 1}
    assert records.attrs["health_label_mapping"] == "UNVERIFIED"
    assert records.attrs["licence"] == "PENDING_VERIFICATION"
    # The loader must not invent a semantic column.
    assert not {"healthy", "is_healthy", "health"} & set(records.columns)


# ---------- loader behaviour on synthetic fixtures (no real data needed) ----------


def _make_fixture(tmp_path, rows, image_ids):
    root = tmp_path / "Mini project " / "DATA"  # include trailing-space folder deliberately
    (root / "Images").mkdir(parents=True)
    for i in image_ids:
        (root / "Images" / f"{i}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    df = pd.DataFrame(
        rows,
        columns=["id", *READINGS, "SPAD_Avg", "Healthy/Unhealthy"],
    )
    df.to_excel(root / "coffee.xlsx", index=False)
    return root


@pytest.fixture
def fixture_cfg(monkeypatch):
    def _cfg(root):
        monkeypatch.setenv("LEAF_DATASET_COFFEE_ROOT", str(root))
        return get_dataset("coffee")

    return _cfg


def test_loader_accepts_consistent_fixture(tmp_path, fixture_cfg):
    rows = [["cof_1", 40, 42, 44, 46, 48, 44.0, 1], ["cof_2", 10, 10, 10, 10, 10, 10.0, 0]]
    root = _make_fixture(tmp_path, rows, ["cof_1", "cof_2"])
    df = load_coffee_records(fixture_cfg(root))
    assert list(df["id"]) == ["cof_1", "cof_2"]
    assert df.loc[0, "spad_mean_computed"] == pytest.approx(44.0)
    assert df.loc[0, "spad_reading_std"] == pytest.approx(np.std([40, 42, 44, 46, 48], ddof=1))


def test_loader_rejects_wrong_average(tmp_path, fixture_cfg):
    rows = [["cof_1", 40, 42, 44, 46, 48, 45.0, 1]]
    root = _make_fixture(tmp_path, rows, ["cof_1"])
    with pytest.raises(DatasetIntegrityError, match="SPAD_Avg"):
        load_coffee_records(fixture_cfg(root))


def test_loader_rejects_missing_reading(tmp_path, fixture_cfg):
    rows = [["cof_1", 40, None, 44, 46, 48, 44.0, 1]]
    root = _make_fixture(tmp_path, rows, ["cof_1"])
    with pytest.raises(DatasetIntegrityError, match="non-numeric"):
        load_coffee_records(fixture_cfg(root))


def test_loader_rejects_record_without_image(tmp_path, fixture_cfg):
    rows = [["cof_1", 40, 42, 44, 46, 48, 44.0, 1], ["cof_2", 10, 10, 10, 10, 10, 10.0, 0]]
    root = _make_fixture(tmp_path, rows, ["cof_1"])
    with pytest.raises(DatasetIntegrityError, match="mismatch"):
        load_coffee_records(fixture_cfg(root))


def test_loader_rejects_image_without_record(tmp_path, fixture_cfg):
    rows = [["cof_1", 40, 42, 44, 46, 48, 44.0, 1]]
    root = _make_fixture(tmp_path, rows, ["cof_1", "cof_99"])
    with pytest.raises(DatasetIntegrityError, match="mismatch"):
        load_coffee_records(fixture_cfg(root))
