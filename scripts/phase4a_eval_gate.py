"""Phase 4A / Step 5: empirical check of the detector + validator gate (VAL leaves + synthetic negatives).

- 64 VAL coffee leaves (never test): detection rate, primary-box confidence, IoU of the detector
  box vs the Phase 2 segmentation-mask bounding box, validator acceptance (recall) / false-reject
  rate, SigLIP score distributions, and SPAD parity of the gated path vs direct predict_spad.
- Programmatic synthetic negatives: blank paper, Gaussian noise, solid green rectangle, line-drawn
  leaf sketch -> must be rejected at detection or validation.
- Optional custom benchmarks (no code changes needed):
      --real-dir DIR       real leaves            -> expected ACCEPT
      --fake-dir DIR       plastic/silk leaves    -> expected REJECT
      --non-leaf-dir DIR   non-leaf objects       -> expected REJECT
      --cluttered-dir DIR  real leaves in clutter -> expected ACCEPT (SPAD run on detector crop,
                                                     flagged out_of_domain_crop_warning)
  Custom results go to reports/phase4_validation/custom/ (val outputs are not touched with --skip-val).

Frozen SPAD artefact hashes are checked before and after the run.

Usage: .venv/bin/python scripts/phase4a_eval_gate.py [--skip-val] [--real-dir D] [--fake-dir D] ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time

import _bootstrap  # noqa: F401
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _bootstrap import ROOT

from leaf_health.config import get_dataset
from leaf_health.models.data import load_dev_frame
from leaf_health.models.predict import predict_spad
from leaf_health.preprocessing.segmentation import segment_leaf
from leaf_health.validation import UNVERIFIED
from leaf_health.validation import leaf_detector as D
from leaf_health.validation import leaf_validator as V
from leaf_health.validation.gated_spad import detect_validate_and_predict_spad

OUT = ROOT / "reports" / "phase4_validation"
FROZEN = ["models/tabular_svr_rbf.joblib", "models/spad_candidate.json", "data/processed/coffee_splits.csv",
          "data/processed/coffee_features.csv", "src/leaf_health/models/predict.py"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
EXPECT = {"real": True, "cluttered": True, "fake": False, "non_leaf": False}
C_OK, C_BAD, C_REF = "#4a6fa5", "#d1495b", "#2a9d8f"


def frozen_hashes() -> dict:
    return {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in FROZEN}


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def mask_bbox(mask) -> list[float] | None:
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def flat(res: dict) -> dict:
    det, val = res["detection"], res["validation"] or {}
    spad = res["spad_result"] or {}
    return {"accepted": res["accepted"], "rejection_stage": res["rejection_stage"],
            "leaf_detected": det["leaf_detected"], "num_detections": det["num_detections"],
            "primary_score": det["primary_score"], "box_area_fraction": det["box_area_fraction"],
            "primary_box": json.dumps(det["primary_box"]),
            "decision": val.get("decision"), "is_valid_leaf": val.get("is_valid_leaf"),
            "stage1_winner": val.get("stage1_winner"),
            "real_leaf_score": val.get("real_leaf_score"), "fake_leaf_score": val.get("fake_leaf_score"),
            "drawing_score": val.get("drawing_score"), "non_leaf_score": val.get("non_leaf_score"),
            "real_vs_fake_margin": val.get("real_vs_fake_margin"),
            "argmax_category": (V.CATEGORIES[int(np.argmax([s["logit"] for s in val["all_prompt_scores"]]))]
                                if val else None),
            "spad_gated": spad.get("spad"), "out_of_domain_crop_warning": res["out_of_domain_crop_warning"]}


def draw_tile(rgb, det_box, ref_box, lines, size=(360, 270)):
    im = rgb.copy()
    t = max(2, int(round(max(im.shape[:2]) / 300)))
    if ref_box is not None:
        cv2.rectangle(im, tuple(map(int, ref_box[:2])), tuple(map(int, ref_box[2:])), (42, 157, 143), t)
    if det_box is not None:
        cv2.rectangle(im, tuple(map(int, det_box[:2])), tuple(map(int, det_box[2:])), (255, 200, 0), t)
    im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
    bar = np.full((18 * len(lines) + 6, size[0], 3), 255, np.uint8)
    for k, (txt, bad) in enumerate(lines):
        cv2.putText(bar, txt, (5, 16 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, .45, (180, 30, 50) if bad else (20, 20, 20), 1, cv2.LINE_AA)
    return np.vstack([bar, im, np.full((8, size[0], 3), 255, np.uint8)])


def sheet(tiles, path, ncol=4):
    if not tiles:
        return
    h = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.full((h - t.shape[0], t.shape[1], 3), 255, np.uint8)]) for t in tiles]
    while len(tiles) % ncol:
        tiles.append(np.full_like(tiles[0], 255))
    gap = lambda t: np.full((t.shape[0], 10, 3), 255, np.uint8)  # noqa: E731
    rows = [np.hstack(sum([[t, gap(t)] for t in tiles[i:i + ncol]], [])[:-1]) for i in range(0, len(tiles), ncol)]
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def tile_for(path, row, ref_box=None, title=None):
    rgb = D.as_rgb(path)
    box = json.loads(row["primary_box"]) if isinstance(row["primary_box"], str) else row["primary_box"]
    l1 = title or row.get("id", "")
    score = "-" if row["primary_score"] is None or pd.isna(row["primary_score"]) else f"{row['primary_score']:.2f}"
    l2 = f"det {score}" + (f"  IoU {row['iou_vs_seg_bbox']:.2f}" if "iou_vs_seg_bbox" in row and pd.notna(row.get("iou_vs_seg_bbox")) else "")
    dec = row["decision"] if row["decision"] else f"REJECT@{row['rejection_stage']}"
    l3 = f"{dec}" + (f"  margin {row['real_vs_fake_margin']:+.2f}" if pd.notna(row.get("real_vs_fake_margin")) else "")
    return draw_tile(rgb, box, ref_box, [(str(l1), False), (l2, False), (l3, not row["accepted"])])


# ------------------------------------------------------------------ val
def eval_val(train_cal: pd.DataFrame | None):
    dev = load_dev_frame()
    va = dev[dev.split == "val"].reset_index(drop=True)
    assert len(va) == 64 and set(va.split) == {"val"}
    img_dir = get_dataset("coffee").path("images_dir")
    rows, t0 = [], time.time()
    for i, r in enumerate(va.itertuples()):
        p = img_dir / f"{r.id}.jpg"
        ts = time.time()
        res = detect_validate_and_predict_spad(p)
        dt = time.time() - ts
        rgb = D.as_rgb(p)
        seg = mask_bbox(segment_leaf(rgb).mask)
        f = flat(res)
        direct = predict_spad(p)["spad"]
        f |= {"id": r.id, "spad_true": r.spad_mean_computed, "spad_reading_std": r.spad_reading_std,
              "seg_bbox": json.dumps(seg), "iou_vs_seg_bbox": iou(res["detection"]["primary_box"], seg) if (seg and f["leaf_detected"]) else np.nan,
              "spad_direct": direct, "spad_parity_abs_diff": abs(f["spad_gated"] - direct) if f["spad_gated"] is not None else np.nan,
              "seconds": round(dt, 2)}
        rows.append(f)
        if (i + 1) % 16 == 0:
            print(f"val {i + 1}/64  {time.time() - t0:.0f}s", flush=True)
    d = pd.DataFrame(rows)
    d = d[["id", *[c for c in d.columns if c != "id"]]]
    d.to_csv(OUT / "val_gate_results.csv", index=False)

    acc = d.accepted.astype(bool)
    ious = d.iou_vs_seg_bbox.dropna()
    summ = {
        "split": "val", "n": int(len(d)),
        "detection_rate": float(d.leaf_detected.mean()),
        "primary_score": {"mean": float(d.primary_score.mean()), "min": float(d.primary_score.min()),
                          "median": float(d.primary_score.median())},
        "num_detections_counts": d.num_detections.value_counts().sort_index().to_dict(),
        "box_area_fraction_median": float(d.box_area_fraction.median()),
        "iou_vs_phase2_mask_bbox": {"mean": float(ious.mean()), "median": float(ious.median()), "min": float(ious.min()),
                                    "frac_ge_0.50": float((ious >= .5).mean()), "frac_ge_0.75": float((ious >= .75).mean()),
                                    "frac_ge_0.90": float((ious >= .9).mean())},
        "validator_stage1_winner_counts": d.stage1_winner.value_counts().to_dict(),
        "real_leaf_acceptance_rate_recall": float(acc.mean()),
        "false_reject_rate": float(1 - acc.mean()),
        "n_rejected": int((~acc).sum()),
        "rejections": d.loc[~acc, ["id", "rejection_stage", "decision", "real_vs_fake_margin", "spad_true"]].to_dict(orient="records"),
        "decision_counts": d.decision.value_counts(dropna=False).to_dict(),
        "plain_argmax_recall_ablation": float((d.argmax_category == "real_leaf").mean()),
        "plain_argmax_counts_ablation": d.argmax_category.value_counts().to_dict(),
        "real_vs_fake_margin": {"min": float(d.real_vs_fake_margin.min()), "median": float(d.real_vs_fake_margin.median()),
                                "max": float(d.real_vs_fake_margin.max()),
                                "spearman_vs_spad": float(d[["real_vs_fake_margin", "spad_true"]].corr(method="spearman").iloc[0, 1])},
        "softmax_score_medians": {c: float(d[f"{c}_score"].median()) for c in V.CATEGORIES},
        "spad_parity_gated_vs_direct_max_abs_diff": float(d.spad_parity_abs_diff.max()) if acc.any() else None,
        "seconds_per_image_cpu_median": float(d.seconds.median()),
    }
    plots_val(d, train_cal)
    contact_val(d, img_dir)
    return d, summ


def plots_val(d, cal):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    for a in ax.flat:
        a.grid(alpha=.25, lw=.6)
        a.spines[["top", "right"]].set_visible(False)
    a = ax[0, 0]
    a.hist(d.primary_score.dropna(), bins=20, range=(0, 1), color=C_OK, edgecolor="white")
    a.axvline(D.BOX_THRESHOLD, color="k", ls=":", lw=1.2, label=f"box_threshold {D.BOX_THRESHOLD}")
    a.set(title="Grounding DINO primary-box score (val, n=64)", xlabel="score", ylabel="leaves"); a.legend(fontsize=8)
    a = ax[0, 1]
    a.hist(d.iou_vs_seg_bbox.dropna(), bins=20, range=(0, 1), color=C_OK, edgecolor="white")
    a.set(title="IoU: detector box vs Phase 2 mask bbox (val)", xlabel="IoU", ylabel="leaves")
    a = ax[0, 2]
    cats = list(V.CATEGORIES)
    a.boxplot([d[f"{c}_score"].dropna() for c in cats], tick_labels=["real", "fake", "drawing", "non-leaf"], widths=.5)
    a.set(title="SigLIP softmax scores on val leaf crops", ylabel="softmax score", ylim=(0, 1))
    a = ax[1, 0]
    bins = np.linspace(min(d.real_vs_fake_margin.min(), cal.margin.min() if cal is not None else 0) - .2,
                       max(d.real_vs_fake_margin.max(), cal.margin.max() if cal is not None else 0) + .2, 30)
    if cal is not None:
        a.hist(cal.margin.dropna(), bins=bins, density=True, color=C_REF, alpha=.45, label="train (calibration, n=298)")
    a.hist(d.real_vs_fake_margin.dropna(), bins=bins, density=True, histtype="step", lw=2, color=C_OK, label="val (n=64)")
    a.axvline(V.FAKE_MARGIN_THRESHOLD, color=C_BAD, lw=1.5, label=f"fake threshold {V.FAKE_MARGIN_THRESHOLD}")
    a.set(title="real − fake logit margin", xlabel="margin (<threshold → REJECT_FAKE_LEAF)", ylabel="density"); a.legend(fontsize=8)
    a = ax[1, 1]
    acc = d.accepted.astype(bool)
    a.scatter(d.spad_true[acc], d.real_vs_fake_margin[acc], s=22, color=C_OK, label="accepted")
    a.scatter(d.spad_true[~acc], d.real_vs_fake_margin[~acc], s=40, marker="x", color=C_BAD, label="rejected")
    a.axhline(V.FAKE_MARGIN_THRESHOLD, color=C_BAD, lw=1, ls="--")
    rho = d[["real_vs_fake_margin", "spad_true"]].corr(method="spearman").iloc[0, 1]
    a.set(title=f"Margin vs measured SPAD (val, Spearman ρ={rho:.2f})", xlabel="measured SPAD", ylabel="real − fake margin"); a.legend(fontsize=8)
    a = ax[1, 2]
    a.hist(d.box_area_fraction, bins=20, range=(0, 1), color=C_OK, edgecolor="white")
    a.set(title="Primary box area / image area (val)", xlabel="fraction", ylabel="leaves")
    fig.tight_layout(); fig.savefig(OUT / "val_gate_distributions.png", dpi=110); plt.close(fig)


def contact_val(d, img_dir):
    rej = d[~d.accepted.astype(bool)]
    edge = d[d.accepted.astype(bool)].nsmallest(3, "real_vs_fake_margin")
    low_iou = d.nsmallest(3, "iou_vs_seg_bbox")
    sample = d.drop(index=set(rej.index) | set(edge.index) | set(low_iou.index)).sample(n=8, random_state=20261124)
    tiles = []
    for tag, part in [("rejected", rej), ("lowest margin", edge), ("lowest IoU", low_iou), ("sample", sample)]:
        for _, r in part.iterrows():
            tiles.append(tile_for(img_dir / f"{r.id}.jpg", r, json.loads(r.seg_bbox), f"{r.id} [{tag}] SPAD {r.spad_true:.1f}"))
    sheet(tiles, OUT / "val_gate_contact_sheet.jpg")


# ------------------------------------------------------------------ synthetic
def synthetic_images(h=768, w=1024) -> dict[str, np.ndarray]:
    blank = np.full((h, w, 3), (200, 205, 205), np.uint8)
    noise = np.clip(np.random.default_rng(20261124).normal(128, 60, (h, w, 3)), 0, 255).astype(np.uint8)
    green = np.full((h, w, 3), (235, 235, 230), np.uint8)
    green[200:568, 250:774] = (40, 130, 40)
    sketch = np.full((h, w, 3), 255, np.uint8)
    cv2.ellipse(sketch, (512, 384), (330, 160), 0, 0, 360, (20, 20, 20), 4)
    cv2.line(sketch, (182, 384), (842, 384), (20, 20, 20), 3)
    for k in range(-4, 5):
        cv2.line(sketch, (512 + k * 60, 384), (512 + k * 60 + 70, 274 if k % 2 else 494), (20, 20, 20), 2)
    return {"blank_paper": blank, "gaussian_noise": noise, "green_rectangle": green, "leaf_sketch": sketch}


def eval_synthetic():
    sd = OUT / "synthetic_negatives"
    sd.mkdir(parents=True, exist_ok=True)
    rows, tiles = [], []
    for name, im in synthetic_images().items():
        p = sd / f"{name}.png"
        cv2.imwrite(str(p), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        f = flat(detect_validate_and_predict_spad(p)) | {"image": name}
        rows.append(f)
        tiles.append(tile_for(p, f, None, name))
    d = pd.DataFrame(rows)
    d = d[["image", *[c for c in d.columns if c != "image"]]]
    d.to_csv(OUT / "synthetic_negatives_results.csv", index=False)
    sheet(tiles, OUT / "synthetic_negatives_sheet.jpg", ncol=4)
    return d, {"n": int(len(d)), "all_rejected": bool((~d.accepted.astype(bool)).all()),
               "rejected_at_detection": int((d.rejection_stage == "detection").sum()),
               "rejected_at_validation": int((d.rejection_stage == "validation").sum()),
               "detector_fired_on": d.loc[d.leaf_detected.astype(bool), "image"].tolist(),
               "per_image": d[["image", "leaf_detected", "primary_score", "rejection_stage", "decision", "stage1_winner"]].to_dict(orient="records")}


# ------------------------------------------------------------------ custom
def eval_custom(dirs: dict) -> dict:
    out = OUT / "custom"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for kind, path in dirs.items():
        if not path:
            summary[kind] = {"status": UNVERIFIED}
            continue
        files = sorted(p for p in path.expanduser().iterdir() if p.suffix.lower() in IMG_EXT)
        rows, tiles = [], []
        for p in files:
            try:
                f = flat(detect_validate_and_predict_spad(p, use_detector_crop=(kind == "cluttered"))) | {"image": p.name}
            except Exception as e:  # unreadable file etc.
                f = {"image": p.name, "error": repr(e), "accepted": None}
            rows.append(f)
            if "error" not in f and len(tiles) < 24:
                tiles.append(tile_for(p, f, None, p.name[:40]))
        d = pd.DataFrame(rows)
        d.to_csv(out / f"custom_{kind}_results.csv", index=False)
        sheet(tiles, out / f"custom_{kind}_sheet.jpg")
        ok = d.dropna(subset=["accepted"])
        correct = ok.accepted.astype(bool) == EXPECT[kind]
        summary[kind] = {"dir": str(path), "n_images": int(len(d)), "n_errors": int(d.accepted.isna().sum()),
                         "expected": "ACCEPT" if EXPECT[kind] else "REJECT",
                         "accept_rate": float(ok.accepted.astype(bool).mean()) if len(ok) else None,
                         "correct_rate": float(correct.mean()) if len(ok) else None,
                         "decision_counts": ok.decision.value_counts(dropna=False).astype(int).to_dict() if len(ok) else {},
                         "rejection_stage_counts": ok.rejection_stage.value_counts(dropna=False).astype(int).to_dict() if len(ok) else {}}
    (out / "custom_benchmark_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-val", action="store_true", help="only run custom benchmarks")
    for k in ("real", "fake", "non-leaf", "cluttered"):
        ap.add_argument(f"--{k}-dir", type=lambda s: __import__("pathlib").Path(s), default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    h0 = frozen_hashes()
    custom_dirs = {"real": a.real_dir, "fake": a.fake_dir, "non_leaf": a.non_leaf_dir, "cluttered": a.cluttered_dir}

    if a.skip_val:
        print(json.dumps(eval_custom(custom_dirs), indent=2, default=str))
        assert frozen_hashes() == h0, "frozen SPAD artefacts changed during the run"
        return

    cal_path = OUT / "validator_calibration_train.csv"
    cal = pd.read_csv(cal_path) if cal_path.exists() else None
    t0 = time.time()
    _, vs = eval_val(cal)
    _, ss = eval_synthetic()
    cs = eval_custom(custom_dirs)
    h1 = frozen_hashes()
    assert h1 == h0, "frozen SPAD artefacts changed during the run"
    summary = {
        "phase": "4A", "detector": {"model_id": D.MODEL_ID, "prompt": D.DEFAULT_PROMPT,
                                    "box_threshold": D.BOX_THRESHOLD, "text_threshold": D.TEXT_THRESHOLD},
        "validator": {"model_id": V.MODEL_ID, "prompts": V.PROMPTS, "thresholds": V.DEFAULT_THRESHOLDS},
        "device": "cpu", "val": vs, "synthetic_negatives": ss, "custom_benchmarks": cs,
        "physical_fake_leaf_rejection": UNVERIFIED, "cluttered_background_detection": UNVERIFIED,
        "frozen_sha256_unchanged": True, "frozen_sha256": h1, "seconds": round(time.time() - t0, 1),
    }
    (OUT / "gate_eval_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: summary[k] for k in ("val", "synthetic_negatives")}, indent=1, default=str))


if __name__ == "__main__":
    main()
