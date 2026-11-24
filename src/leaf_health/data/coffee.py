"""Coffee leaf image + measured SPAD dataset.

Loads the SPAD meter readings recorded in ``coffee.xlsx`` and pairs each record with
its image file. Values are read as recorded; nothing is imputed or generated.

The ``Healthy/Unhealthy`` column is exposed as ``health_label_raw`` (0/1 as stored).
Its meaning is UNVERIFIED and must not be mapped to healthy/unhealthy until confirmed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from leaf_health.config import DatasetConfig, get_dataset

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
AVG_TOLERANCE = 0.05  # SPAD units; allows for float/rounding noise in the recorded average


class DatasetIntegrityError(ValueError):
    """Raised when the labels and images do not line up exactly."""


def _index_images(images_dir: Path) -> dict[str, Path]:
    images: dict[str, Path] = {}
    for p in images_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            if p.stem in images:
                raise DatasetIntegrityError(f"Duplicate image stem '{p.stem}' in {images_dir}")
            images[p.stem] = p
    return images


def load_coffee_records(cfg: DatasetConfig | None = None) -> pd.DataFrame:
    """Return one row per leaf: id, image_path, the 5 SPAD readings, recorded average,
    recomputed mean, and the raw (unverified) health label.

    Raises DatasetIntegrityError if any record lacks an image, any image lacks a record,
    a SPAD value is missing/non-numeric, or the recorded average disagrees with the
    mean of the five readings.
    """
    cfg = cfg or get_dataset("coffee")
    reading_cols: list[str] = list(cfg["spad_reading_columns"])
    avg_col: str = cfg["spad_average_column"]
    id_col: str = cfg["id_column"]
    health_col: str = cfg["health_label_column"]

    df = pd.read_excel(cfg.path("labels_file"), engine="openpyxl")

    missing_cols = {id_col, avg_col, health_col, *reading_cols} - set(df.columns)
    if missing_cols:
        raise DatasetIntegrityError(f"Missing columns: {sorted(missing_cols)}")

    df[id_col] = df[id_col].astype(str).str.strip()
    if df[id_col].duplicated().any():
        dups = df.loc[df[id_col].duplicated(), id_col].tolist()
        raise DatasetIntegrityError(f"Duplicate ids: {dups[:10]}")

    spad = df[reading_cols + [avg_col]].apply(pd.to_numeric, errors="coerce")
    if spad.isna().any().any():
        bad = df.loc[spad.isna().any(axis=1), id_col].tolist()
        raise DatasetIntegrityError(f"Missing/non-numeric SPAD values for ids: {bad[:10]}")

    mean5 = spad[reading_cols].mean(axis=1)
    diff = (mean5 - spad[avg_col]).abs()
    if (diff > AVG_TOLERANCE).any():
        bad = df.loc[diff > AVG_TOLERANCE, id_col].tolist()
        raise DatasetIntegrityError(f"{avg_col} != mean of readings for ids: {bad[:10]}")

    images = _index_images(cfg.path("images_dir"))
    ids = set(df[id_col])
    no_image = sorted(ids - images.keys())
    no_record = sorted(images.keys() - ids)
    if no_image or no_record:
        raise DatasetIntegrityError(
            f"Image/record mismatch. Records without image: {no_image[:10]}; "
            f"images without record: {no_record[:10]}"
        )

    out = pd.DataFrame(
        {
            "id": df[id_col],
            "image_path": df[id_col].map(images),
            **{c: spad[c].astype(np.float64) for c in reading_cols},
            "spad_avg_recorded": spad[avg_col].astype(np.float64),
            "spad_mean_computed": mean5.astype(np.float64),
            "spad_reading_std": spad[reading_cols].std(axis=1, ddof=1).astype(np.float64),
            "health_label_raw": df[health_col],
        }
    )
    out.attrs["health_label_mapping"] = cfg["health_label_mapping"]
    out.attrs["licence"] = cfg["licence"]
    return out
