"""Phase 2 / Step 2b: content-based near-duplicate (same physical leaf) detection.

Requires masks from phase2_02_segmentation_qc.py.

1. POSITIVE CONTROL: for 20 seeded leaves, synthesise a "re-photograph" (rotate 90-180°,
   rescale 0.85, brightness/contrast change, JPEG re-encode) and match it against the original.
   This calibrates what a true duplicate looks like.
2. Exhaustive all-pairs SIFT+RANSAC matching over the 425 real leaves (90,100 pairs).
3. Pairs with inliers >= threshold become duplicate groups (union-find) used by the splitter.

Outputs -> reports/phase2_audit/:
  near_duplicate_positive_control.csv, near_duplicate_sift_pairs_top50.csv,
  near_duplicate_groups.csv (overwrites the pHash-based one), near_duplicates_sift.png,
  near_duplicate_summary.json
"""

from __future__ import annotations

import json
import os

import _bootstrap  # noqa: F401
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _bootstrap import AUDIT_DIR, ROOT

from leaf_health.data.coffee import load_coffee_records
from leaf_health.data.near_duplicates import all_pairs_inliers, leaf_sift, match_inliers
from leaf_health.preprocessing.io import load_working_rgb
from leaf_health.preprocessing.segmentation import segment_leaf

MASK_DIR = ROOT / "data" / "interim" / "masks"
SEED = 20261124


def synth_rephoto(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = rgb.shape[:2]
    angle = float(rng.uniform(90, 180))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 0.85)
    out = cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(205, 205, 200))
    out = np.clip(out.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)


def draw_pair(ra, rb, fa, fb, out_path, title):
    from leaf_health.data.near_duplicates import RANSAC_REPROJ_PX, RATIO
    (pa, da), (pb, db) = fa, fb
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    best = {}
    for m, n in (p for p in knn if len(p) == 2):
        if m.distance < RATIO * n.distance and (m.trainIdx not in best or m.distance < best[m.trainIdx].distance):
            best[m.trainIdx] = m
    good = list(best.values())
    src, dst = pa[[m.queryIdx for m in good]], pb[[m.trainIdx for m in good]]
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_REPROJ_PX)
    inl = inl.ravel().astype(bool)
    w = ra.shape[1]
    canvas = np.hstack([ra, rb]).copy()
    for (x1, y1), (x2, y2) in zip(src[inl], dst[inl]):
        cv2.line(canvas, (int(x1), int(y1)), (int(x2) + w, int(y2)), (255, 0, 0), 2)
    scale = np.hypot(M[0, 0], M[1, 0]); rot = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    cv2.putText(canvas, f"{title}: {inl.sum()} inliers, scale={scale:.3f}, rot={rot:.1f}deg, "
                f"shift=({M[0, 2]:.0f},{M[1, 2]:.0f})px", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    cv2.setRNGSeed(SEED)
    rec = load_coffee_records()
    ids = rec.id.tolist()
    feats, rgbs = [], {}
    for r in rec.itertuples(index=False):
        rgb = load_working_rgb(r.image_path)
        mask = cv2.imread(str(MASK_DIR / f"{r.id}.png"), cv2.IMREAD_GRAYSCALE) > 0
        feats.append(leaf_sift(rgb, mask))
        rgbs[r.id] = rgb
    n_kp = np.array([len(f[0]) for f in feats])

    # --- positive control ---
    rng = np.random.default_rng(SEED)
    ctrl = []
    for i in rng.choice(len(ids), 20, replace=False):
        syn = synth_rephoto(rgbs[ids[i]], rng)
        ps, ds = leaf_sift(syn, segment_leaf(syn).mask)
        good, inl = match_inliers(*feats[i], ps, ds)
        ctrl.append({"id": ids[i], "good_matches": good, "inliers": inl})
    ctrl = pd.DataFrame(ctrl)
    ctrl.to_csv(AUDIT_DIR / "near_duplicate_positive_control.csv", index=False)

    # --- all pairs ---
    rows = all_pairs_inliers(feats, workers=max(1, (os.cpu_count() or 2) - 1))
    pairs = pd.DataFrame(rows, columns=["i", "j", "good_matches", "inliers"])
    pairs["id_a"] = [ids[i] for i in pairs.i]
    pairs["id_b"] = [ids[j] for j in pairs.j]
    pairs = pairs.drop(columns=["i", "j"])

    # Threshold: well above the real-pair background, well below the control minimum.
    bg_max = int(pairs.inliers.max())
    ctrl_min = int(ctrl.inliers.min())
    threshold = max(25, int(np.ceil(0.5 * ctrl_min)))
    dup = pairs[pairs.inliers >= threshold]

    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in dup[["id_a", "id_b"]].itertuples(index=False, name=None):
        parent[find(a)] = find(b)
    roots = sorted({find(i) for i in ids})
    gid = {r: f"g{k:03d}" for k, r in enumerate(roots)}
    groups = pd.DataFrame({"id": ids, "dup_group": [gid[find(i)] for i in ids]})
    groups["group_size"] = groups.groupby("dup_group").id.transform("size")
    groups["method"] = f"SIFT+RANSAC inliers>={threshold}"
    groups.to_csv(AUDIT_DIR / "near_duplicate_groups.csv", index=False)
    pairs.nlargest(50, "inliers").to_csv(AUDIT_DIR / "near_duplicate_sift_pairs_top50.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(pairs.inliers, bins=range(0, max(bg_max, ctrl.inliers.max()) + 5), color="#4a6fa5", log=True,
            label=f"all {len(pairs):,} real pairs")
    ax.hist(ctrl.inliers, bins=range(0, ctrl.inliers.max() + 5), color="#d1495b", alpha=.8, label="positive control (synthetic re-photo)")
    ax.axvline(threshold - .5, color="k", ls="--", label=f"duplicate threshold ≥{threshold}")
    ax.set(xlabel="RANSAC inliers (leaf-only SIFT)", ylabel="pairs (log)", title="Same-leaf detection: real pairs vs positive control")
    ax.legend(); fig.tight_layout(); fig.savefig(AUDIT_DIR / "near_duplicates_sift.png", dpi=120); plt.close(fig)

    summary = {
        "n_pairs": len(pairs), "keypoints_per_leaf": {"min": int(n_kp.min()), "median": float(np.median(n_kp)), "max": int(n_kp.max())},
        "real_pairs_inliers": pairs.inliers.describe(percentiles=[.5, .99, .999]).round(2).to_dict(),
        "real_pairs_inliers_max": bg_max,
        "positive_control_inliers": ctrl.inliers.describe().round(2).to_dict(),
        "threshold": threshold, "n_duplicate_pairs": int(len(dup)),
        "n_groups_size_gt1": int((groups.group_size > 1).sum()),
        "duplicate_pairs": dup.to_dict("records"),
    }
    (AUDIT_DIR / "near_duplicate_summary.json").write_text(json.dumps(summary, indent=2))

    # Visual evidence for every flagged pair: side-by-side with RANSAC inlier matches drawn.
    idx = {k: n for n, k in enumerate(ids)}
    for ia, ib in dup[["id_a", "id_b"]].itertuples(index=False, name=None):
        draw_pair(rgbs[ia], rgbs[ib], feats[idx[ia]], feats[idx[ib]],
                  AUDIT_DIR / f"near_duplicate_candidate_{ia}_{ib}.jpg", f"{ia} vs {ib}")
    print(json.dumps({k: v for k, v in summary.items() if k != "duplicate_pairs"}, indent=1))
    print(pairs.nlargest(10, "inliers").to_string(index=False))


if __name__ == "__main__":
    main()
