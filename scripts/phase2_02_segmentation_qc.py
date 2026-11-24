"""Phase 2 / Step 4: segment all 425 leaves, measure mask quality, cache masks, make contact sheets.

Outputs:
  data/interim/masks/<id>.png                 binary masks at working resolution (regenerable cache)
  reports/phase2_audit/segmentation_qc.csv    per-leaf metrics + flags
  reports/phase2_audit/segmentation_summary.json
  reports/phase2_audit/seg_sheet_random.jpg, seg_sheet_lowest_coverage.jpg,
  seg_sheet_highest_coverage.jpg, seg_sheet_flagged.jpg, segmentation_metrics.png
"""

from __future__ import annotations

import json

import _bootstrap  # noqa: F401
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _bootstrap import AUDIT_DIR, ROOT

from leaf_health.data.coffee import load_coffee_records
from leaf_health.preprocessing.io import WORKING_MAX_SIDE, load_rgb, resize_max_side
from leaf_health.preprocessing.segmentation import lab_chroma, overlay, segment_leaf

MASK_DIR = ROOT / "data" / "interim" / "masks"
SEED = 20261124
TILE_W = 360


def solidity(mask: np.ndarray) -> float:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(c))
    return float(mask.sum() / hull) if hull else 0.0


def tile_triplet(rgb, mask, label):
    def fit(img):
        h, w = img.shape[:2]
        return cv2.resize(img, (TILE_W, round(h * TILE_W / w)), interpolation=cv2.INTER_AREA)
    m3 = np.repeat((mask.astype(np.uint8) * 255)[..., None], 3, axis=2)
    row = np.hstack([fit(rgb), np.full((round(rgb.shape[0] * TILE_W / rgb.shape[1]), 6, 3), 255, np.uint8),
                     fit(m3), np.full((round(rgb.shape[0] * TILE_W / rgb.shape[1]), 6, 3), 255, np.uint8),
                     fit(overlay(rgb, mask))])
    bar = np.full((26, row.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, row, np.full((8, row.shape[1], 3), 255, np.uint8)])


def contact_sheet(ids, qc, paths, title, fname):
    if not ids:
        return
    head = np.full((40, TILE_W * 3 + 12, 3), 255, np.uint8)
    cv2.putText(head, f"{title}   [original | mask | overlay]", (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    rows = [head]
    for i in ids:
        rgb = resize_max_side(load_rgb(paths[i]))
        mask = cv2.imread(str(MASK_DIR / f"{i}.png"), cv2.IMREAD_GRAYSCALE) > 0
        q = qc.loc[i]
        flags = q["qc_flags"] or "-"
        rows.append(tile_triplet(rgb, mask, f"{i}  coverage={q.coverage:.3f}  solidity={q.solidity:.3f}  "
                                            f"margin={q.chroma_margin:.1f}  flags={flags}"))
    # two columns to keep sheets compact
    half = (len(rows) - 1 + 1) // 2
    left, right = rows[1:1 + half], rows[1 + half:]
    def stack(rs, h):
        s = np.vstack(rs) if rs else np.zeros((0, rows[0].shape[1], 3), np.uint8)
        return np.vstack([s, np.full((h - s.shape[0], s.shape[1], 3), 255, np.uint8)])
    h = max(sum(r.shape[0] for r in left), sum(r.shape[0] for r in right))
    body = np.hstack([stack(left, h), np.full((h, 20, 3), 255, np.uint8), stack(right, h)])
    head = np.hstack([head, np.full((40, body.shape[1] - head.shape[1], 3), 255, np.uint8)])
    cv2.imwrite(str(AUDIT_DIR / fname), cv2.cvtColor(np.vstack([head, body]), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    rec = load_coffee_records()
    paths = dict(zip(rec.id, rec.image_path))
    rows = []
    for r in rec.itertuples(index=False):
        rgb = resize_max_side(load_rgb(r.image_path))
        s = segment_leaf(rgb)
        cv2.imwrite(str(MASK_DIR / f"{r.id}.png"), s.mask.astype(np.uint8) * 255)
        ch = lab_chroma(rgb)
        bg95 = float(np.percentile(ch[~s.mask], 95))
        lf05 = float(np.percentile(ch[s.mask], 5)) if s.mask.any() else 0.0
        x, y, w, h = s.bbox
        rows.append({"id": r.id, "height": rgb.shape[0], "width": rgb.shape[1], "coverage": s.coverage,
                     "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h,
                     "chroma_threshold": s.chroma_threshold, "otsu_threshold": s.otsu_threshold,
                     "largest_component_share": s.largest_component_share, "hole_fill_fraction": s.hole_fill_fraction,
                     "border_sides_touched": s.border_sides_touched, "solidity": solidity(s.mask) if s.mask.any() else 0,
                     "bg_chroma_p95": bg95, "leaf_chroma_p05": lf05, "chroma_margin": lf05 - bg95,
                     "flags_core": ";".join(s.flags)})
    qc = pd.DataFrame(rows)

    # dataset-relative outlier flags (robust z on coverage), plus quality thresholds
    med, mad = qc.coverage.median(), (qc.coverage - qc.coverage.median()).abs().median()
    qc["coverage_robust_z"] = (qc.coverage - med) / (1.4826 * mad)
    extra = []
    for q in qc.itertuples():
        f = [q.flags_core] if q.flags_core else []
        if abs(q.coverage_robust_z) > 3.5:
            f.append("coverage_outlier")
        if q.solidity < 0.85:
            f.append("low_solidity")
        if q.chroma_margin < 5:
            f.append("low_chroma_margin")
        extra.append(";".join(f))
    qc["qc_flags"] = extra
    qc.drop(columns="flags_core").to_csv(AUDIT_DIR / "segmentation_qc.csv", index=False)
    qc = qc.set_index("id")

    # Working-resolution validity check: full-res vs upscaled working-res mask IoU on a sample
    rng = np.random.default_rng(SEED)
    sample = sorted(rng.choice(qc.index, 10, replace=False))
    ious = {}
    for i in sample:
        full = load_rgb(paths[i])
        mf = segment_leaf(full).mask  # same params, full resolution (kernels relatively smaller)
        mw = cv2.imread(str(MASK_DIR / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
        mw = cv2.resize(mw, (full.shape[1], full.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        ious[i] = float((mf & mw).sum() / (mf | mw).sum())

    flagged = qc[qc["qc_flags"] != ""]
    summary = {
        "n": len(qc), "working_resolution": f"{qc.width.iloc[0]}x{qc.height.iloc[0]} (max side {WORKING_MAX_SIDE})",
        "coverage": qc.coverage.describe(percentiles=[.01, .05, .5, .95, .99]).round(4).to_dict(),
        "solidity": qc.solidity.describe(percentiles=[.01, .05, .5]).round(4).to_dict(),
        "chroma_margin": qc.chroma_margin.describe(percentiles=[.01, .05, .5]).round(2).to_dict(),
        "chroma_threshold": qc.chroma_threshold.describe().round(2).to_dict(),
        "largest_component_share_min": round(float(qc.largest_component_share.min()), 4),
        "hole_fill_fraction_max": round(float(qc.hole_fill_fraction.max()), 4),
        "border_sides_touched_counts": qc.border_sides_touched.value_counts().sort_index().to_dict(),
        "n_flagged": int(len(flagged)),
        "flag_counts": pd.Series([f for fl in qc["qc_flags"] for f in fl.split(";") if f]).value_counts().to_dict(),
        "flagged_ids": flagged.index.tolist(),
        "fullres_vs_working_iou_sample": {k: round(v, 4) for k, v in ious.items()},
        "fullres_vs_working_iou_min": round(min(ious.values()), 4),
    }
    (AUDIT_DIR / "segmentation_summary.json").write_text(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(qc.coverage, bins=30, color="#3a7d44", edgecolor="white"); ax[0].set(title="Mask coverage (fraction of frame)", xlabel="coverage", ylabel="leaves")
    ax[1].hist(qc.solidity, bins=30, color="#4a6fa5", edgecolor="white"); ax[1].axvline(.85, color="red", ls="--"); ax[1].set(title="Mask solidity (area / convex hull)", xlabel="solidity")
    ax[2].hist(qc.chroma_margin, bins=30, color="#a57c4a", edgecolor="white"); ax[2].axvline(5, color="red", ls="--"); ax[2].set(title="Chroma margin (leaf p5 − background p95)", xlabel="LAB chroma units")
    fig.tight_layout(); fig.savefig(AUDIT_DIR / "segmentation_metrics.png", dpi=120); plt.close(fig)

    rand_ids = sorted(rng.choice(qc.index, 12, replace=False), key=lambda s: int(s.split("_")[1]))
    contact_sheet(rand_ids, qc, paths, f"Random sample (seed {SEED})", "seg_sheet_random.jpg")
    contact_sheet(qc.nsmallest(8, "coverage").index.tolist(), qc, paths, "Lowest coverage", "seg_sheet_lowest_coverage.jpg")
    contact_sheet(qc.nlargest(8, "coverage").index.tolist(), qc, paths, "Highest coverage", "seg_sheet_highest_coverage.jpg")
    contact_sheet(qc.nsmallest(8, "solidity").index.tolist(), qc, paths, "Lowest solidity", "seg_sheet_lowest_solidity.jpg")
    contact_sheet(flagged.index.tolist()[:16], qc, paths, "Flagged (first 16)", "seg_sheet_flagged.jpg")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
