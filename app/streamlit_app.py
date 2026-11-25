"""Leaf Health Analysis — local Streamlit UI (Phase 5).

Launch (offline once the pretrained weights are cached):
    HF_HUB_OFFLINE=1 .venv/bin/streamlit run app/streamlit_app.py

Thin UI over ``leaf_health.pipeline.report.analyze_leaf_with_visuals``. It adds no modelling of its
own and shows only verified outputs; unbuilt modules are listed as NOT_ENABLED_PENDING_VERIFIED_DATA.
Importing this file does nothing (the UI only renders when run by Streamlit as __main__).
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from leaf_health.pipeline import NOT_ENABLED  # noqa: E402
from leaf_health.pipeline.report import (  # noqa: E402
    LOCKED_TEST_BENCHMARK, analyze_leaf_with_visuals, report_to_json, report_to_markdown)

SAMPLE_IDS = ("cof_1", "cof_2")      # TRAIN leaves only (checked against the split manifest at runtime)
UPLOAD_TYPES = ["jpg", "jpeg", "png", "webp"]
STATUS_LABEL = {
    "ACTIVE_VERIFIED": "✅ Active & verified",
    "ACTIVE_VERIFIED_IN_DOMAIN": "✅ Active & verified (in-domain)",
    "ACTIVE_PARTIALLY_VERIFIED": "🟡 Active, partially verified",
    NOT_ENABLED: "⛔ Not enabled (pending verified data)",
}


@st.cache_resource(show_spinner="Loading pretrained models (first run only)…")
def warm_models(device: str) -> bool:
    """Load Grounding DINO, SigLIP and the frozen SPAD model once per device; reused across reruns."""
    from leaf_health.models import predict
    from leaf_health.validation import leaf_detector, leaf_validator
    leaf_detector._load(device)
    leaf_validator._load(device)
    predict._load(str(predict.DEFAULT_META))
    return True


@st.cache_data(show_spinner=False)
def sample_images() -> dict[str, str]:
    """Up to two local TRAIN coffee images for a quick demo (never test; empty if dataset absent)."""
    try:
        from leaf_health.config import get_dataset
        from leaf_health.data.splits import get_split_ids
        train = set(get_split_ids("train"))
        img_dir = get_dataset("coffee").path("images_dir")
        return {i: str(img_dir / f"{i}.jpg") for i in SAMPLE_IDS if i in train and (img_dir / f"{i}.jpg").exists()}
    except Exception:
        return {}


def available_devices() -> list[str]:
    try:
        import torch
        return ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]
    except Exception:
        return ["cpu"]


def run_analysis(source: dict, use_crop: bool, device: str):
    """Analyse an upload (written to a temp dir that is always removed) or a local sample path."""
    warm_models(device)
    if source["kind"] == "upload":
        suffix = Path(source["name"]).suffix.lower() or ".png"
        with tempfile.TemporaryDirectory(prefix="leaf_upload_") as td:
            p = Path(td) / f"upload{suffix}"
            p.write_bytes(source["data"])
            return analyze_leaf_with_visuals(p, use_crop, device, input_filename=source["name"])
    return analyze_leaf_with_visuals(source["path"], use_crop, device, input_filename=Path(source["path"]).name)


def render_report(report: dict, visuals: dict):
    # ---- gate banner
    if report["accepted"]:
        st.success("**Accepted** — real leaf detected and validated; SPAD estimated.", icon="✅")
    else:
        st.error(f"**Rejected at stage `{report['rejection_stage']}`** — {report['rejection_reason']}", icon="🚫")

    # ---- SPAD card
    s = report.get("spad_estimation")
    c1, c2 = st.columns([1, 2])
    with c1:
        if s and s.get("spad") is not None:
            st.metric("Estimated SPAD (chlorophyll meter units)", f"{s['spad']:.1f}",
                      help="Estimate of the mean of 5 SPAD-meter readings. Model: svr_rbf.")
            st.caption(f"Typical error ± {LOCKED_TEST_BENCHMARK['mae']} SPAD (locked test MAE, n={LOCKED_TEST_BENCHMARK['n']}, "
                       f"R² {LOCKED_TEST_BENCHMARK['r2']})")
            st.caption(f"QC: {'OK' if s['ok'] else 'FAILED'}"
                       + (" · out-of-domain crop" if s["out_of_domain_crop_warning"] else ""))
        else:
            st.metric("Estimated SPAD", "—")
            st.caption("Not computed: input was rejected.")
    with c2:
        if s:
            for a in s["advisories"]:
                st.warning(a, icon="⚠️")
            st.info(s["interpretation_note"], icon="ℹ️")

    # ---- visuals
    v1, v2 = st.columns(2)
    with v1:
        st.image(visuals["detection_overlay"], caption="Input + Grounding DINO detection box", width="stretch")
    with v2:
        if visuals.get("segmentation_overlay") is not None:
            st.image(visuals["segmentation_overlay"],
                     caption=f"Phase 2 segmentation mask — {visuals['segmentation_overlay_source']}", width="stretch")
        else:
            st.info("Segmentation overlay is shown only for accepted inputs.")

    # ---- technical details
    with st.expander("Detection details (Grounding DINO)"):
        st.json(report["detection"])
    with st.expander("Validation details (SigLIP prompt scores & margin)"):
        v = report["validation"]
        if v is None:
            st.write("Validator not run (no leaf detected).")
        else:
            st.write(f"Decision **{v['decision']}** · real−fake margin **{v['real_vs_fake_margin']:.3f}** "
                     f"(reject as fake below {v['thresholds']['fake_margin_threshold']})")
            st.dataframe([{k: p[k] for k in ("category", "prompt", "softmax", "sigmoid", "logit")}
                          for p in v["all_prompt_scores"]], hide_index=True, width="stretch")
            st.json(v["thresholds"])
    with st.expander("SPAD QC flags"):
        st.json(s["qc"] if s else {"spad": None, "reason": "input rejected before SPAD estimation"})

    # ---- coverage & caveats
    st.subheader("Pipeline coverage")
    st.dataframe([{"Module": c["module"], "Status": STATUS_LABEL.get(c["status"], c["status"]), "Evidence / reason": c["evidence"]}
                  for c in report["pipeline_coverage"]], hide_index=True, width="stretch")
    st.subheader("Scientific caveats")
    st.markdown("\n".join(f"- {c}" for c in report["scientific_caveats"]))

    # ---- export
    stem = Path(report["input_filename"]).stem or "leaf"
    d1, d2 = st.columns(2)
    d1.download_button("Download report (.json)", report_to_json(report), f"{stem}_leaf_report.json", "application/json")
    d2.download_button("Download report (.md)", report_to_markdown(report), f"{stem}_leaf_report.md", "text/markdown")


def main():
    st.set_page_config(page_title="Leaf Health Analysis", page_icon="🍃", layout="wide")
    st.title("🍃 Leaf Health Analysis")
    st.caption("Leaf detection → real-leaf validation → SPAD chlorophyll estimate. Coffee leaves photographed "
               "on light neutral paper. No health, disease, nutrient or remedy outputs are generated.")

    with st.sidebar:
        st.header("Input")
        up = st.file_uploader("Leaf image", type=UPLOAD_TYPES)
        samples = sample_images()
        sample = None
        if samples:
            st.caption("…or try a local training-set sample:")
            cols = st.columns(len(samples))
            for col, (sid, path) in zip(cols, samples.items()):
                if col.button(f"Sample {sid}", width="stretch"):
                    st.session_state["sample"] = path
            sample = st.session_state.get("sample")
        st.header("Options")
        use_crop = st.toggle("Use detector crop for SPAD (cluttered background — experimental / out-of-domain)", value=False)
        device = st.selectbox("Compute device", available_devices(), index=0)
        st.caption(f"HF offline mode: {'on' if os.environ.get('HF_HUB_OFFLINE') == '1' else 'off'}")

    if up is not None:
        st.session_state.pop("sample", None)
        data = up.getvalue()
        source = {"kind": "upload", "name": up.name, "data": data}
        key = ("upload", hashlib.sha256(data).hexdigest(), use_crop, device)
    elif sample:
        source = {"kind": "sample", "path": sample}
        key = ("sample", sample, use_crop, device)
    else:
        st.info("Upload a leaf photo (or pick a sample) in the sidebar to start.")
        return

    if st.session_state.get("result_key") != key:
        with st.spinner("Analysing leaf…"):
            try:
                st.session_state["result"] = run_analysis(source, use_crop, device)
                st.session_state["result_key"] = key
            except Exception as e:  # unreadable image etc.
                st.session_state.pop("result_key", None)
                st.error(f"Could not analyse this image: {e}")
                return
    render_report(*st.session_state["result"])


if __name__ == "__main__":
    main()
