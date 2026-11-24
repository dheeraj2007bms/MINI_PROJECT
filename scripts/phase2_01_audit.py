"""Phase 2 / Step 2: full coffee dataset audit (read-only).

Outputs -> reports/phase2_audit/:
  image_audit.csv, image_summary.csv, exif_summary.csv,
  exact_duplicates.csv, phash_* (whole-image pHash: REJECTED as a grouping signal — see
  phase2_03_near_duplicates.py; kept only as audit evidence),
  spad_summary.csv, spad_outliers.csv, health_label_raw_summary.csv,
  *.png plots
No model training, no predictions. Health label reported as raw codes only.
"""

from __future__ import annotations

import itertools
import json

import _bootstrap  # noqa: F401
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _bootstrap import AUDIT_DIR
from PIL import ExifTags, Image

from leaf_health.data.coffee import load_coffee_records
from leaf_health.data.hashing import dihedral_phashes, hamming, sha256_file
from leaf_health.preprocessing.io import load_rgb, resize_max_side

NEAR_DUP_THRESHOLD = 10  # pHash Hamming distance (of 64 bits), min over 8 rotations/flips
READINGS = ["SPAD_1", "SPAD_2", "SPAD_3", "SPAD_4", "SPAD_5"]
EXIF_FIELDS = ["Make", "Model", "DateTime", "DateTimeOriginal", "Orientation", "ExposureTime",
               "FNumber", "ISOSpeedRatings", "FocalLength", "Flash", "WhiteBalance", "Software"]
TAGS = {v: k for k, v in ExifTags.TAGS.items()}


def _exif(path) -> dict:
    with Image.open(path) as im:
        ex = im.getexif()
        merged = dict(ex)
        try:
            merged.update(ex.get_ifd(0x8769))  # Exif sub-IFD (exposure, ISO, DateTimeOriginal ...)
        except Exception:  # noqa: BLE001
            pass
        out = {"raw_width": im.width, "raw_height": im.height, "pil_mode": im.mode}
    for f in EXIF_FIELDS:
        v = merged.get(TAGS[f])
        out[f"exif_{f}"] = float(v) if hasattr(v, "numerator") else v
    return out


def audit_images(records: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[int]]]:
    rows, hashes = [], {}
    for r in records.itertuples(index=False):
        p = r.image_path
        row = {"id": r.id, "file": p.name, "file_bytes": p.stat().st_size, "sha256": sha256_file(p)}
        try:
            rgb = load_rgb(p)  # FULL decode, EXIF orientation applied
            h, w = rgb.shape[:2]
            row.update(decode_ok=True, width=w, height=h, channels=rgb.shape[2] if rgb.ndim == 3 else 1,
                       dtype=str(rgb.dtype), aspect_ratio=round(w / h, 4),
                       mean_R=rgb[..., 0].mean(), mean_G=rgb[..., 1].mean(), mean_B=rgb[..., 2].mean(),
                       pct_saturated_255=float((rgb == 255).any(axis=2).mean() * 100),
                       pct_black_0=float((rgb == 0).all(axis=2).mean() * 100))
            hashes[r.id] = dihedral_phashes(resize_max_side(rgb, 256))
        except Exception as exc:  # noqa: BLE001
            row.update(decode_ok=False, error=repr(exc))
        row.update(_exif(p))
        rows.append(row)
    return pd.DataFrame(rows), hashes


def duplicate_analysis(img: pd.DataFrame, hashes: dict[str, list[int]]):
    exact = img[img.duplicated("sha256", keep=False)].sort_values("sha256")[["id", "sha256"]]

    ids = sorted(hashes)
    pairs = []
    for a, b in itertools.combinations(ids, 2):
        d = min(hamming(hashes[a][0], v) for v in hashes[b])
        pairs.append((a, b, d))
    pairs_df = pd.DataFrame(pairs, columns=["id_a", "id_b", "phash_min_dihedral_hamming"])
    near = pairs_df[pairs_df.phash_min_dihedral_hamming <= NEAR_DUP_THRESHOLD]
    top20 = pairs_df.nsmallest(20, "phash_min_dihedral_hamming")

    # Union-find groups over exact + near duplicates
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    links = list(near[["id_a", "id_b"]].itertuples(index=False, name=None))
    for _, grp in exact.groupby("sha256"):
        g = grp["id"].tolist()
        links += [(g[0], o) for o in g[1:]]
    for a, b in links:
        parent[find(a)] = find(b)
    roots = {i: find(i) for i in ids}
    root_ids = {r: f"g{n:03d}" for n, r in enumerate(sorted(set(roots.values())))}
    groups = pd.DataFrame({"id": ids, "dup_group": [root_ids[roots[i]] for i in ids]})
    groups["group_size"] = groups.groupby("dup_group")["id"].transform("size")

    nn = pairs_df.melt(id_vars="phash_min_dihedral_hamming", value_vars=["id_a", "id_b"], value_name="id")
    nn = nn.groupby("id")["phash_min_dihedral_hamming"].min()
    return exact, near, top20, groups, nn, pairs_df


def spad_analysis(rec: pd.DataFrame):
    def summ(s: pd.Series) -> dict:
        q = s.quantile([0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
        return {"count": s.size, "min": s.min(), "max": s.max(), "mean": s.mean(), "median": s.median(),
                "std": s.std(ddof=1), **{f"q{int(k*100):02d}": v for k, v in q.items()}}

    summary = pd.DataFrame({c: summ(rec[c]) for c in ["spad_mean_computed", "spad_reading_std"]}).T

    out = []
    for col in ["spad_mean_computed", "spad_reading_std"]:
        q1, q3 = rec[col].quantile([0.25, 0.75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        for r in rec[(rec[col] < lo) | (rec[col] > hi)].itertuples():
            out.append({"id": r.id, "rule": f"{col} outside Tukey fences [{lo:.2f}, {hi:.2f}]",
                        "value": getattr(r, col)})
    # Within-leaf single-reading outliers: |reading - leaf median| > 10 SPAD units
    vals = rec[READINGS].to_numpy()
    med = np.median(vals, axis=1, keepdims=True)
    dev = np.abs(vals - med)
    for i in np.where(dev.max(axis=1) > 10)[0]:
        j = int(dev[i].argmax())
        out.append({"id": rec.id.iloc[i], "rule": f"single reading {READINGS[j]} deviates >10 SPAD from leaf median",
                    "value": float(vals[i, j]), "leaf_median": float(med[i, 0])})
    # Identical SPAD 5-tuples across different ids (possible duplicated records)
    tup = rec[READINGS].round(2).astype(str).agg("|".join, axis=1)
    for t, grp in rec[tup.duplicated(keep=False)].groupby(tup):
        out.append({"id": ",".join(grp.id), "rule": "identical 5-reading SPAD tuple shared by ids", "value": t})
    return summary, pd.DataFrame(out)


def health_raw_summary(rec: pd.DataFrame) -> pd.DataFrame:
    g = rec.groupby("health_label_raw")
    df = g["spad_mean_computed"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
    df.insert(0, "n_leaves", g.size())
    df["spad_reading_std_mean"] = g["spad_reading_std"].mean()
    df.index = [f"raw_code_{int(i)}" for i in df.index]
    df.index.name = "health_label_raw (UNVERIFIED meaning)"
    return df


def plots(rec, img, nn, near_pairs_df):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(rec.spad_mean_computed, bins=30, color="#3a7d44", edgecolor="white")
    ax[0].set(title="SPAD (mean of 5 readings) per leaf", xlabel="SPAD", ylabel="leaves")
    ax[1].boxplot([rec.spad_mean_computed], vert=False, tick_labels=["spad_mean"])
    ax[1].set(title="SPAD mean boxplot (Tukey whiskers)", xlabel="SPAD")
    ax[2].scatter(rec.spad_mean_computed, rec.spad_reading_std, s=10, alpha=.6)
    ax[2].set(title="Within-leaf reading std vs mean", xlabel="SPAD mean", ylabel="std of 5 readings")
    fig.tight_layout(); fig.savefig(AUDIT_DIR / "spad_distribution.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(rec.spad_reading_std, bins=30, color="#777", edgecolor="white")
    ax[0].set(title="Within-leaf SPAD std (5 readings)", xlabel="std", ylabel="leaves")
    codes = sorted(rec.health_label_raw.unique())
    ax[1].boxplot([rec.loc[rec.health_label_raw == c, "spad_mean_computed"] for c in codes],
                  tick_labels=[f"raw code {c}" for c in codes])
    ax[1].set(title="SPAD mean by health_label_raw\n(code meaning UNVERIFIED)", ylabel="SPAD")
    fig.tight_layout(); fig.savefig(AUDIT_DIR / "spad_within_leaf_and_raw_label.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(nn.values, bins=range(0, 40), color="#4a6fa5", edgecolor="white")
    ax[0].axvline(NEAR_DUP_THRESHOLD + .5, color="red", ls="--", label=f"near-dup threshold ≤{NEAR_DUP_THRESHOLD}")
    ax[0].set(title="Nearest-neighbour pHash distance per image", xlabel="Hamming (min over 8 rotations/flips)",
              ylabel="images"); ax[0].legend()
    ax[1].hist(img.file_bytes / 1e6, bins=30, color="#a57c4a", edgecolor="white")
    ax[1].set(title="JPEG file size", xlabel="MB", ylabel="images")
    fig.tight_layout(); fig.savefig(AUDIT_DIR / "duplicates_and_filesize.png", dpi=120); plt.close(fig)

    dt = pd.to_datetime(img["exif_DateTimeOriginal"].fillna(img["exif_DateTime"]),
                        format="%Y:%m:%d %H:%M:%S", errors="coerce")
    if dt.notna().any():
        m = rec.set_index("id").loc[img.id]
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.scatter(dt, m.spad_mean_computed.values, s=10, alpha=.6)
        ax.set(title="SPAD mean vs EXIF capture time (batch-effect check)", xlabel="capture time", ylabel="SPAD")
        fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(AUDIT_DIR / "spad_vs_capture_time.png", dpi=120)
        plt.close(fig)


def closest_pairs_sheet(rec, top20):
    paths = dict(zip(rec.id, rec.image_path))
    tiles = []
    for r in top20.head(8).itertuples(index=False):
        pair = []
        for i in (r.id_a, r.id_b):
            t = resize_max_side(load_rgb(paths[i]), 300)
            t = cv2.copyMakeBorder(t, 0, 300 - t.shape[0], 0, 300 - t.shape[1], cv2.BORDER_CONSTANT, value=(255,) * 3)
            cv2.putText(t, f"{i}  d={r.phash_min_dihedral_hamming}", (4, 292), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 0, 0), 1)
            pair.append(t)
        tiles.append(np.hstack(pair + [np.full((300, 10, 3), 255, np.uint8)]))
    rows = [np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)]
    cv2.imwrite(str(AUDIT_DIR / "phash_closest_pairs_top8.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


def main():
    rec = load_coffee_records()
    img, hashes = audit_images(rec)
    img.to_csv(AUDIT_DIR / "image_audit.csv", index=False)

    ok = img[img.decode_ok]
    summary = {
        "n_images": len(img), "n_decoded_ok": int(img.decode_ok.sum()),
        "resolutions_after_exif_orientation": ok.groupby(["width", "height"]).size().rename("n").reset_index().to_dict("records"),
        "raw_stored_resolutions": img.groupby(["raw_width", "raw_height"]).size().rename("n").reset_index().to_dict("records"),
        "aspect_ratios": ok.aspect_ratio.value_counts().to_dict(),
        "channels": ok.channels.value_counts().to_dict(), "dtypes": ok.dtype.value_counts().to_dict(),
        "pil_modes": img.pil_mode.value_counts().to_dict(),
        "file_MB": img.file_bytes.div(1e6).describe().round(3).to_dict(),
        "pct_pixels_clipped_255_mean": round(ok.pct_saturated_255.mean(), 3),
        "pct_pixels_clipped_255_max": round(ok.pct_saturated_255.max(), 3),
    }
    (AUDIT_DIR / "image_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    exif_cols = [c for c in img.columns if c.startswith("exif_")]
    ex = []
    for c in exif_cols:
        vc = img[c].astype(str).value_counts(dropna=False)
        ex.append({"field": c, "n_unique": vc.size, "n_missing": int(img[c].isna().sum()),
                   "top_values": "; ".join(f"{k} ({v})" for k, v in vc.head(6).items())})
    pd.DataFrame(ex).to_csv(AUDIT_DIR / "exif_summary.csv", index=False)

    exact, near, top20, groups, nn, pairs = duplicate_analysis(img, hashes)
    exact.to_csv(AUDIT_DIR / "exact_duplicates.csv", index=False)
    near.to_csv(AUDIT_DIR / "phash_near_duplicate_pairs_REJECTED_METHOD.csv", index=False)
    top20.to_csv(AUDIT_DIR / "phash_closest_pairs_top20.csv", index=False)
    groups.to_csv(AUDIT_DIR / "phash_groups_REJECTED_METHOD.csv", index=False)
    pd.Series(pairs.phash_min_dihedral_hamming).describe().to_csv(AUDIT_DIR / "phash_pairwise_distance_summary.csv")

    spad_sum, outliers = spad_analysis(rec)
    spad_sum.to_csv(AUDIT_DIR / "spad_summary.csv")
    outliers.to_csv(AUDIT_DIR / "spad_outliers.csv", index=False)
    health_raw_summary(rec).to_csv(AUDIT_DIR / "health_label_raw_summary.csv")

    plots(rec, img, nn, pairs)
    closest_pairs_sheet(rec, top20)

    print(json.dumps({k: summary[k] for k in ["n_images", "n_decoded_ok", "resolutions_after_exif_orientation",
                                              "channels", "pil_modes"]}, default=str))
    print("exact duplicate images:", len(exact), "| near-dup pairs (<=%d):" % NEAR_DUP_THRESHOLD, len(near),
          "| groups with size>1:", int((groups.group_size > 1).sum()))
    print("pairwise pHash distance:", pairs.phash_min_dihedral_hamming.describe().round(2).to_dict())
    print(top20.head(10).to_string(index=False))
    print(pd.read_csv(AUDIT_DIR / "exif_summary.csv").to_string(index=False))
    print(spad_sum.round(3).to_string())
    print(outliers.to_string(index=False))
    print(health_raw_summary(rec).round(2).to_string())


if __name__ == "__main__":
    main()
