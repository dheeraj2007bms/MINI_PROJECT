"""Phase 4B step 1: audit both BRACOL exports and build the locked, leakage-free 70/15/15 split.

    PYTHONPATH=src .venv/bin/python scripts/phase4b_01_bracol_audit_split.py

Outputs
  reports/phase4b_health/bracol_audit.json      layout, counts, readability, labels, duplicates, export overlap
  reports/phase4b_health/bracol_split_summary.csv  per-split label prevalence
  reports/phase4b_health/bracol_near_duplicates.jpg  side-by-side of any near-duplicate pairs
  data/processed/bracol_splits.csv (+ .meta.json with SHA-256 lock)

Refuses to overwrite an existing manifest whose content would differ (the split is locked once made).
Never opens the coffee SPAD data. Read-only on data/raw/bracol.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from leaf_health.config import get_dataset  # noqa: E402
from leaf_health.data import bracol as B  # noqa: E402

OUT = ROOT / "reports" / "phase4b_health"


def layout(root: Path) -> dict:
    out = {}
    for d in sorted(p for p in root.rglob("*") if p.is_dir()):
        files = [f for f in d.iterdir() if f.is_file()]
        if files:
            exts = pd.Series([f.suffix.lower() or f.name for f in files]).value_counts().to_dict()
            out[str(d.relative_to(root))] = {k: int(v) for k, v in exts.items()}
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = get_dataset("bracol")
    rev = B.scan_export(cfg.path("export_dir"))
    org = B.scan_export(cfg.path("original_export_dir"))

    def summary(df):
        return {"images": len(df), "unique_sha256": int(df.sha256.nunique()), "unique_leaf_ids": int(df.leaf_id.nunique()),
                "unreadable": int((~df.readable).sum()), "image_sizes_hxw": {f"{h}x{w}": int(n) for (h, w), n in
                                                                             df.groupby(["height", "width"]).size().items()},
                "missing_label_files": int((~df.label_file_exists).sum()), "malformed_label_lines": int(df.bad_label_lines.sum()),
                "roboflow_split_counts": df.roboflow_split.value_counts().to_dict(),
                "boxes_per_class": {k: int(df[f"n_boxes_{k}"].sum()) for k in B.LABELS},
                "images_with_class": {k: int(df[f"y_{k}"].sum()) for k in B.LABELS},
                "images_no_annotated_symptom": int(df[B.NO_SYMPTOM].sum()),
                "images_by_n_labels": {int(k): int(v) for k, v in df.n_labels.value_counts().sort_index().items()},
                "label_set_counts": df.label_set.value_counts().to_dict()}

    # cross-export overlap: same leaf id -> same photo?
    common = sorted(set(rev.leaf_id) & set(org.leaf_id), key=int)
    r_ix, o_ix = rev.set_index("leaf_id"), org.set_index("leaf_id")
    hd = [sum(a != b for a, b in zip(r_ix.dhash[i], o_ix.dhash[i])) for i in common]
    label_disagree = sum(any(r_ix.at[i, f"y_{k}"] != o_ix.at[i, f"y_{k}"] for k in B.LABELS) for i in common)
    split_disagree = sum(r_ix.at[i, "roboflow_split"] != o_ix.at[i, "roboflow_split"] for i in common)

    groups, pairs = B.near_duplicate_groups(rev)
    rev["group_id"] = groups
    df = B.make_bracol_splits(rev)

    cols = ["leaf_id", "group_id", "split", "stratum", "label_set", "n_labels", *[f"y_{k}" for k in B.LABELS],
            B.NO_SYMPTOM, *[f"n_boxes_{k}" for k in B.LABELS], "roboflow_split", "image_relpath", "sha256"]
    manifest = df[cols]
    new_bytes = manifest.to_csv(index=False, lineterminator="\n").encode()
    if B.MANIFEST_PATH.exists() and B.MANIFEST_PATH.read_bytes() != new_bytes:
        print(f"REFUSING: {B.MANIFEST_PATH} exists and differs - the BRACOL split is locked.", file=sys.stderr)
        return 2
    B.MANIFEST_PATH.write_bytes(new_bytes)
    import hashlib
    sha = hashlib.sha256(new_bytes).hexdigest()
    counts = manifest.split.value_counts().reindex(list(B.SPLITS)).to_dict()
    meta = {
        "dataset": "bracol", "export": str(cfg.settings["export_dir"]), "seed": B.DEFAULT_SEED,
        "fractions": B.DEFAULT_FRACTIONS, "counts": {k: int(v) for k, v in counts.items()},
        "unit_of_assignment": f"group_id (exact SHA-256 duplicates + 256-bit dHash distance <= {B.NEAR_DUP_DHASH_MAX})",
        "stratification": f"image label combination (combos with < {B.MIN_STRATUM} images pooled as 'rare_multi_label')",
        "labels": list(B.LABELS), "label_derivation": "y_<class> = 1 if the YOLO label file has >= 1 box of that class",
        "no_annotated_symptom": "empty label file; NOT asserted to be a verified healthy leaf",
        "roboflow_splits_ignored": "Roboflow's own train/valid/test assignment is NOT used (it differs between the two exports)",
        "test_locked": True,
        "test_policy": "BRACOL TEST SPLIT IS LOCKED. Not used for training, tuning, threshold selection or model selection. "
                       "Only scripts/phase4b_03_bracol_test_eval.py reads it, once, via get_bracol_split('test', allow_bracol_test=True).",
        "manifest_sha256": sha, "created": date.today().isoformat(),
    }
    B.META_PATH.write_text(json.dumps(meta, indent=2) + "\n")

    prev = (manifest.groupby("split")[[*[f"y_{k}" for k in B.LABELS], B.NO_SYMPTOM]].mean().round(4)
            .reindex(list(B.SPLITS)))
    prev.insert(0, "n", manifest.split.value_counts().reindex(list(B.SPLITS)))
    prev.to_csv(OUT / "bracol_split_summary.csv")

    # near-duplicate visual
    if pairs:
        tiles = []
        for a, b, _, _ in pairs[:6]:
            ims = [cv2.resize(cv2.imread(str(cfg.path("export_dir") / rev.set_index("leaf_id").at[i, "image_relpath"])),
                              (512, 256)) for i in (a, b)]
            tiles.append(np.hstack(ims))
        cv2.imwrite(str(OUT / "bracol_near_duplicates.jpg"), np.vstack(tiles))

    gsize = df.group_id.value_counts()
    audit = {
        "dataset_root": str(cfg.root.relative_to(ROOT)),
        "directory_layout_file_counts": layout(cfg.root),
        "label_format": "YOLOv8 detection (class cx cy w h per line); classes from data.yaml",
        "class_names": list(B.LABELS),
        "label_type": "MULTI-LABEL: an image can carry boxes of several classes; image-level labels derived from box presence",
        "reviewed_export": summary(rev), "original_export": summary(org),
        "export_overlap": {"original_ids_in_reviewed": len(common), "original_only_ids": len(set(org.leaf_id) - set(rev.leaf_id)),
                           "same_photo_max_dhash_distance": int(max(hd)) if hd else None,
                           "label_disagreements_on_shared_ids": int(label_disagree),
                           "roboflow_split_disagreements_on_shared_ids": int(split_disagree),
                           "decision": "use REVIEWED only (superset of the same photos; mixing exports would leak leaves across splits)"},
        "duplicates": {"exact_sha256_duplicate_images": int(len(rev) - rev.sha256.nunique()),
                       "near_duplicate_pairs": [{"a": a, "b": b, "dhash_distance": d, "exact": e} for a, b, d, e in pairs],
                       "groups": int(df.group_id.nunique()), "multi_image_groups": int((gsize > 1).sum())},
        "split": {"counts": meta["counts"], "manifest_sha256": sha,
                  "groups_crossing_splits": int((df.groupby("group_id").split.nunique() > 1).sum()),
                  "prevalence_by_split": prev.reset_index().to_dict(orient="records")},
    }
    (OUT / "bracol_audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n")
    print(json.dumps({k: audit[k] for k in ("reviewed_export", "export_overlap", "duplicates", "split")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
