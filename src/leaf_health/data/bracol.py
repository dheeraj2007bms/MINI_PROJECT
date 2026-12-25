"""BRACOL (Arabica coffee leaf biotic stress) - index, leakage-free split and BRACOL test lock.

Source: Roboflow YOLOv8 *detection* export ``BRACOL_REVIEWED`` (see configs/paths.toml [datasets.bracol]).
Labels are lesion boxes for 4 classes (Cercospora, Miner, Phoma, Rust). Image-level labels are derived
*only* from box presence -> multi-label targets. An image with an empty label file is recorded as
``no_annotated_symptom``; it is NOT asserted to be a verified healthy leaf.

The BRACOL test split is LOCKED: ``get_bracol_split("test")`` raises ``TestSetLockedError`` unless
``allow_bracol_test=True`` is passed (only scripts/phase4b_03_bracol_test_eval.py does this). This lock is
independent of the coffee-SPAD lock in ``leaf_health.data.splits``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from leaf_health.config import PROJECT_ROOT, get_dataset
from leaf_health.data.splits import SPLITS, TestSetLockedError, _apportion  # reuse, unmodified

LABELS = ("Cercospora", "Miner", "Phoma", "Rust")         # YOLO class-index order (data.yaml)
NO_SYMPTOM = "no_annotated_symptom"
REMEDY_KEYS = {"Cercospora": "cercospora", "Miner": "leaf_miner", "Phoma": "phoma", "Rust": "rust"}
DEFAULT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
DEFAULT_SEED = 20261125
NEAR_DUP_DHASH_MAX = 12          # 256-bit dHash Hamming distance; conservative (groups, never drops)
MIN_STRATUM = 8                  # rarer label combinations are pooled into one stratum
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "bracol_splits.csv"
META_PATH = PROJECT_ROOT / "data" / "processed" / "bracol_splits.meta.json"
_ID_RE = re.compile(r"^(?P<id>.+?)_jpg\.rf\.[0-9a-f]+\.jpg$")

__all__ = ["LABELS", "NO_SYMPTOM", "REMEDY_KEYS", "TestSetLockedError", "export_dir", "read_class_names",
           "scan_export", "near_duplicate_groups", "make_bracol_splits", "load_bracol_manifest",
           "get_bracol_split", "manifest_sha256"]


def export_dir(key: str = "export_dir") -> Path:
    return get_dataset("bracol").path(key)


def read_class_names(export: Path) -> list[str]:
    """``names`` list from the export's data.yaml (parsed without PyYAML)."""
    m = re.search(r"^names:\s*(\[.*\])\s*$", (export / "data.yaml").read_text(), re.M)
    if not m:
        raise ValueError(f"no names list in {export / 'data.yaml'}")
    return list(ast.literal_eval(m.group(1)))


def leaf_id_from_name(name: str) -> str:
    m = _ID_RE.match(name)
    if not m:
        raise ValueError(f"unexpected BRACOL filename: {name}")
    return m.group("id")


def _dhash(gray: np.ndarray) -> np.ndarray:
    import cv2
    g = cv2.resize(gray, (17, 16), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).ravel()


def scan_export(export: Path | None = None, *, check_images: bool = True) -> pd.DataFrame:
    """One row per image: id, paths, Roboflow split, SHA-256, readability/size, box counts, derived labels."""
    import cv2
    export = Path(export or export_dir())
    names = read_class_names(export)
    if tuple(names) != LABELS:
        raise ValueError(f"class names {names} != expected {LABELS}")
    rows = []
    for rf_split in ("train", "valid", "test"):
        for img in sorted((export / rf_split / "images").glob("*.jpg")):
            data = img.read_bytes()
            lab = export / rf_split / "labels" / (img.stem + ".txt")
            counts = dict.fromkeys(LABELS, 0)
            bad_lines = 0
            for line in (lab.read_text().splitlines() if lab.exists() else []):
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != 5:
                    bad_lines += 1
                counts[LABELS[int(parts[0])]] += 1
            row = {"leaf_id": leaf_id_from_name(img.name), "image_relpath": str(img.relative_to(export)),
                   "roboflow_split": rf_split, "label_file_exists": lab.exists(), "bad_label_lines": bad_lines,
                   "sha256": hashlib.sha256(data).hexdigest()}
            if check_images:
                im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
                row |= {"readable": im is not None, "height": None if im is None else im.shape[0],
                        "width": None if im is None else im.shape[1],
                        "dhash": None if im is None else "".join("1" if b else "0" for b in _dhash(im))}
            for k in LABELS:
                row[f"n_boxes_{k}"] = counts[k]
                row[f"y_{k}"] = int(counts[k] > 0)
            present = [k for k in LABELS if counts[k]]
            row["label_set"] = "+".join(present) if present else NO_SYMPTOM
            row["n_labels"] = len(present)
            row[NO_SYMPTOM] = int(not present)
            rows.append(row)
    df = pd.DataFrame(rows)
    df["leaf_id_int"] = df.leaf_id.astype(int)
    return df.sort_values("leaf_id_int").drop(columns="leaf_id_int").reset_index(drop=True)


def near_duplicate_groups(df: pd.DataFrame, max_dist: int = NEAR_DUP_DHASH_MAX) -> tuple[pd.Series, list[tuple]]:
    """Union-find groups over exact SHA-256 duplicates and dHash-near pairs. Returns (group_id, pairs)."""
    n = len(df)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = []
    H = np.array([[c == "1" for c in h] for h in df.dhash])
    D = (H[:, None, :] != H[None, :, :]).sum(-1)
    sha = df.sha256.to_numpy()
    for i in range(n):
        for j in range(i + 1, n):
            if sha[i] == sha[j] or D[i, j] <= max_dist:
                pairs.append((df.leaf_id.iat[i], df.leaf_id.iat[j], int(D[i, j]), bool(sha[i] == sha[j])))
                parent[find(i)] = find(j)
    roots = [find(i) for i in range(n)]
    first = {}
    gid = [first.setdefault(r, df.leaf_id.iat[i]) for i, r in enumerate(roots)]
    return pd.Series([f"g{g}" for g in gid], index=df.index, name="group_id"), pairs


def make_bracol_splits(df: pd.DataFrame, *, seed: int = DEFAULT_SEED,
                       fractions: dict[str, float] = DEFAULT_FRACTIONS) -> pd.DataFrame:
    """Deterministic group-level split stratified by label combination (rare combos pooled)."""
    df = df.copy()
    combo_counts = df.label_set.value_counts()
    df["stratum"] = [s if combo_counts[s] >= MIN_STRATUM else "rare_multi_label" for s in df.label_set]
    # a group takes the stratum of its first member (groups are almost always singletons)
    g = df.groupby("group_id", sort=True).agg(stratum=("stratum", "first"), size=("leaf_id", "size")).reset_index()
    rng = np.random.default_rng(seed)
    strata = sorted(g.stratum.unique())
    assign = {}
    bins = [g[g.stratum == s].sort_values("group_id").group_id.tolist() for s in strata]
    for members in bins:
        rng.shuffle(members)
    for members, cnt in zip(bins, _apportion([len(b) for b in bins], fractions)):
        it = iter(members)
        for split in SPLITS:
            for _ in range(cnt[split]):
                assign[next(it)] = split
    df["split"] = df.group_id.map(assign)
    assert df.split.notna().all()
    return df


def manifest_sha256(path: Path = MANIFEST_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_bracol_manifest(path: Path = MANIFEST_PATH, verify: bool = True) -> pd.DataFrame:
    """Load the split manifest; if ``verify``, require it to be byte-identical to the locked SHA-256."""
    if verify:
        meta = json.loads(META_PATH.read_text())
        if manifest_sha256(path) != meta["manifest_sha256"]:
            raise RuntimeError("bracol_splits.csv changed since it was locked (sha256 mismatch)")
    return pd.read_csv(path, dtype={"leaf_id": str, "group_id": str})


def get_bracol_split(split: str, *, allow_bracol_test: bool = False, path: Path = MANIFEST_PATH) -> pd.DataFrame:
    """Rows of one BRACOL split. The test split is LOCKED for the one-time final evaluation."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if split == "test" and not allow_bracol_test:
        raise TestSetLockedError("The BRACOL test split is LOCKED for the one-time final evaluation "
                                 "(scripts/phase4b_03_bracol_test_eval.py).")
    m = load_bracol_manifest(path)
    return m[m.split == split].reset_index(drop=True)


def image_path(row) -> Path:
    return export_dir() / row["image_relpath"]
