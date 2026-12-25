"""Leaf Health Analysis — local Streamlit UI (Phase 5; responsive phone + desktop layout).

Launch (offline once the pretrained weights are cached):
    HF_HUB_OFFLINE=1 .venv/bin/streamlit run app/streamlit_app.py
Open on a phone over the same Wi-Fi (prints the LAN URL + a scannable QR code):
    .venv/bin/python scripts/run_mobile_ui.py

Thin UI over ``leaf_health.pipeline.report.analyze_leaf_with_visuals``. It adds no modelling of its
own and shows only verified outputs: SPAD, the BRACOL coffee-leaf stress classifier (Phase 4B) and grounded,
citation-backed remedy guidance for classifier-detected stresses. Unbuilt modules are listed as
NOT_ENABLED_PENDING_VERIFIED_DATA.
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
from leaf_health.pipeline import lan_qr  # noqa: E402
from leaf_health.pipeline.report import (  # noqa: E402
    LOCKED_TEST_BENCHMARK, analyze_leaf_with_visuals, report_to_json, report_to_markdown)

SAMPLE_IDS = ("cof_1", "cof_2")      # TRAIN leaves only (checked against the split manifest at runtime)
UPLOAD_TYPES = ["jpg", "jpeg", "png", "webp"]
INPUT_MODES = ("📤 Upload photo", "📷 Take photo", "🍃 Sample leaves")
STATUS_LABEL = {
    "ACTIVE_VERIFIED": "✅ Active & verified",
    "ACTIVE_VERIFIED_IN_DOMAIN": "✅ Active & verified (in-domain)",
    "ACTIVE_PARTIALLY_VERIFIED": "🟡 Active, partially verified",
    NOT_ENABLED: "⛔ Not enabled (pending verified data)",
}
# Layout-only CSS: tighter gutters on phones, wrapping (not truncated) metric values, larger touch targets.
MOBILE_CSS = """<style>
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"], .block-container { padding: 1.25rem 0.85rem 3rem !important; }
  h1 { font-size: 1.55rem !important; }
  [data-testid="stMetricValue"] { font-size: 1.6rem !important; }
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] *, [data-testid="stMetricLabel"] * {
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
  overflow-wrap: anywhere;
}
.stButton button, .stDownloadButton button { min-height: 2.75rem; }
</style>"""


@st.cache_resource(show_spinner="Loading pretrained models (first run only)…")
def warm_models(device: str) -> bool:
    """Load Grounding DINO, SigLIP and the frozen SPAD model once per device; reused across reruns."""
    from leaf_health.models import predict
    from leaf_health.validation import leaf_detector, leaf_validator
    leaf_detector._load(device)
    leaf_validator._load(device)
    predict._load(str(predict.DEFAULT_META))
    from leaf_health.health import predict as health_predict
    if health_predict.is_available():
        health_predict._load(device)
    return True


def health_available() -> bool:
    try:
        from leaf_health.health import predict as health_predict
        return health_predict.is_available()
    except Exception:
        return False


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


def run_analysis(source: dict, use_crop: bool, device: str, use_health: bool = True):
    """Analyse an upload / camera capture (written to a temp dir that is always removed) or a local sample path."""
    warm_models(device)
    if source["kind"] == "upload":
        suffix = Path(source["name"]).suffix.lower() or ".png"
        with tempfile.TemporaryDirectory(prefix="leaf_upload_") as td:
            p = Path(td) / f"upload{suffix}"
            p.write_bytes(source["data"])
            return analyze_leaf_with_visuals(p, use_crop, device, input_filename=source["name"], use_health=use_health)
    return analyze_leaf_with_visuals(source["path"], use_crop, device, input_filename=Path(source["path"]).name,
                                     use_health=use_health)


# ---------------------------------------------------------------- phone access (LAN URL + QR)

def server_lan_url() -> tuple[str, str | None]:
    """URL a phone on the same Wi-Fi can open for *this* server, plus a warning if LAN access is impossible."""
    port = int(st.get_option("server.port") or 8501)
    addr = st.get_option("server.address")
    scheme = "https" if st.get_option("server.sslCertFile") else "http"
    if addr in ("localhost", "127.0.0.1", "::1"):
        return (f"{scheme}://localhost:{port}",
                "This server only accepts connections from this computer. Relaunch with "
                "`.venv/bin/python scripts/run_mobile_ui.py` to open it on a phone.")
    ip = addr if addr and addr not in ("0.0.0.0", "::") else lan_qr.get_lan_ip()
    warn = None if ip != lan_qr.LOOPBACK else "No local network address detected — connect this computer to Wi-Fi."
    return lan_qr.build_lan_url(port, ip, scheme=scheme), warn


@st.cache_data(show_spinner=False, ttl=300)
def qr_png(url: str) -> bytes | None:
    try:
        return lan_qr.render_qr_png_bytes(url)
    except Exception:          # segno missing etc. — the URL is still shown as text
        return None


def render_phone_access():
    with st.expander("📱 Open on phone (QR code)"):
        url, warn = server_lan_url()
        if warn:
            st.warning(warn, icon="⚠️")
        png = qr_png(url)
        if png:
            st.image(png, width=200)
        st.code(url, language=None)
        st.caption("Scan with the phone camera. The phone and this computer must be on the same Wi-Fi; allow "
                   "Python through the macOS firewall if prompted.")


# ---------------------------------------------------------------- input

def _set_active(kind: str):
    st.session_state["active"] = kind


def _pick_sample(path: str):
    st.session_state["sample"] = path
    st.session_state["active"] = "sample"


def sample_buttons(samples: dict[str, str], where: str):
    cols = st.columns(len(samples))
    for col, (sid, path) in zip(cols, samples.items()):
        col.button(f"Sample {sid}", key=f"{where}_sample_{sid}", width="stretch", on_click=_pick_sample, args=(path,))


def render_input(samples: dict[str, str]):
    """Main-page input card (no need to open the collapsed sidebar on a phone). Returns (upload, camera)."""
    up = cam = None
    with st.container(border=True):
        mode = st.radio("Input source", INPUT_MODES, horizontal=True, label_visibility="collapsed", key="input_mode")
        if mode == INPUT_MODES[0]:
            up = st.file_uploader("Leaf image", type=UPLOAD_TYPES, key="upload_file",
                                  on_change=_set_active, args=("upload",))
            st.caption("On a phone this also offers **Take Photo** from the browser's file picker.")
        elif mode == INPUT_MODES[1]:
            cam = st.camera_input("Capture leaf photo", key="camera_file", on_change=_set_active, args=("camera",))
            st.caption("The live camera needs HTTPS or localhost. Over plain `http://<LAN-IP>` the browser blocks it — "
                       "use **Upload photo → Take Photo** instead (see MOBILE_UI_REPORT.md).")
        elif samples:
            st.caption("Local coffee **training-set** leaves (never test images):")
            sample_buttons(samples, "main")
        else:
            st.info("No local sample images available (dataset not present).")
        st.caption("Best results: one coffee leaf, flat on light neutral paper, evenly lit, filling most of the frame.")
    return up, cam


def render_options() -> tuple[bool, str, bool]:
    with st.expander("⚙️ Analysis options"):
        use_crop = st.toggle("Use detector crop for SPAD (cluttered background — experimental / out-of-domain)", value=False)
        device = st.selectbox("Compute device", available_devices(), index=0)
        has_health = health_available()
        use_health = st.toggle("Coffee leaf stress classifier + remedies (BRACOL)", value=has_health,
                               disabled=not has_health,
                               help=None if has_health else "Checkpoint models/bracol_health_best.pt not found.")
        st.caption(f"HF offline mode: {'on' if os.environ.get('HF_HUB_OFFLINE') == '1' else 'off'}")
    return use_crop, device, use_health


def render_sidebar(samples: dict[str, str]):
    with st.sidebar:
        st.header("Quick start")
        if samples:
            st.caption("Try a local training-set sample:")
            sample_buttons(samples, "sb")
        render_phone_access()
        st.caption("Input and analysis options are on the main page.")


def select_source(up, cam, use_crop: bool, device: str, use_health: bool):
    """Most recent input wins (upload, camera capture or sample). Returns (source, cache key) or (None, None)."""
    active, sample = st.session_state.get("active"), st.session_state.get("sample")
    opts = (use_crop, device, use_health)
    if active == "sample" and sample:
        return {"kind": "sample", "path": sample}, ("sample", sample, *opts)
    if up is not None and active != "camera":
        data = up.getvalue()
        return {"kind": "upload", "name": up.name, "data": data}, ("upload", hashlib.sha256(data).hexdigest(), *opts)
    if cam is not None:
        data = cam.getvalue()
        return ({"kind": "upload", "name": "camera_capture" + (Path(cam.name).suffix or ".jpg"), "data": data},
                ("camera", hashlib.sha256(data).hexdigest(), *opts))
    return None, None


# ---------------------------------------------------------------- results

def render_summary(report: dict):
    """Compact header: gate banner + SPAD / primary-stress metrics (stack vertically on narrow screens)."""
    if report["accepted"]:
        st.success("**Accepted** — real leaf detected and validated; SPAD estimated.", icon="✅")
    else:
        st.error(f"**Rejected at stage `{report['rejection_stage']}`** — {report['rejection_reason']}", icon="🚫")

    s = report.get("spad_estimation")
    c1, c2 = st.columns(2)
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
        if "health_classification" not in report:
            st.metric("Stress classifier", "Off")
            st.caption("BRACOL classifier disabled or checkpoint absent.")
        elif (h := report["health_classification"]) is None:
            st.metric("Predicted class", "—")
            st.caption("Not run: the input was rejected before classification.")
        else:
            st.metric("Predicted class", h["predicted_class"].replace("_", " "),
                      help="Multi-label EfficientNet-B0 trained on BRACOL (Arabica coffee).")
            st.caption(f"Confidence {h['confidence']:.2f} — {h['confidence_definition']}")
    if s:
        for a in s["advisories"]:
            st.warning(a, icon="⚠️")
        st.info(s["interpretation_note"], icon="ℹ️")


def render_remedies(report: dict):
    st.subheader("Remedy & management advisory")
    ra = report["remedy_advisory"]
    if ra is None:
        st.info("Not run: no classifier diagnosis for this input.")
        return
    for res in ra["results"]:
        if not res["remedy_available"]:
            st.info(f"`{res['status']}` — {res['message']}", icon="ℹ️")
            continue
        rem = res["remedy"]
        with st.container(border=True):
            st.markdown(f"**{rem['canonical_name']}** · `{res['matched_disease']}` · p={res['confidence']:.2f}")
            st.caption(f"Causal agent: {rem['causal_agent_type']}")
            st.warning(res["safety_disclaimer"], icon="⚠️")
            t1, t2, t3, t4 = st.tabs(["Cultural", "Scouting", "Management", "Sources"])
            t1.markdown("**Cultural & sanitation**\n\n" + "\n".join(f"- {x}" for x in rem["cultural_and_sanitation_steps"]))
            t2.markdown("**Scouting & monitoring**\n\n" + "\n".join(f"- {x}" for x in rem["scouting_and_monitoring_notes"]))
            t3.markdown("**General management classes**\n\n" + "\n".join(f"- {x}" for x in rem["general_management_classes"]))
            t4.markdown("\n".join(f"- {r['citation']} [{('doi:' + r['doi']) if r['doi'] else 'link'}]({r['url']})"
                                   for r in res["source_references"]))


def render_classification(report: dict):
    st.subheader("Coffee leaf stress classification (BRACOL)")
    h = report["health_classification"]
    if h is None:
        st.info("Not run: the input was rejected before classification.")
        return
    det = {d["class"] for d in h["detected_stresses"]}
    st.dataframe([{"Class": k, "Probability": p, "Threshold": h["thresholds"][k], "Detected": k in det}
                  for k, p in h["probabilities"].items()], hide_index=True, width="stretch",
                 column_config={"Probability": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f")})
    t = (h.get("benchmark") or {}).get("test")
    if t:
        st.caption(f"Locked BRACOL test (n={t['n']}): macro-F1 {t['macro_f1']:.3f}, "
                   f"macro balanced accuracy {t['macro_balanced_accuracy']:.3f}")
    st.info("Arabica coffee domain only (single leaf on light paper, BRACOL). Probabilities are independent per "
            "class. 'no annotated symptom' is not a verified healthy verdict.", icon="ℹ️")
    with st.expander("Classifier caveats"):
        st.markdown("\n".join(f"- {c}" for c in h["caveats"]))


def render_health(report: dict):
    """Remedy & Management Advisory first (actionable), then the Disease Classification Card (only when enabled)."""
    if "health_classification" not in report:
        return
    render_remedies(report)
    render_classification(report)


def render_report(report: dict, visuals: dict):
    render_summary(report)
    render_health(report)

    # ---- visuals (side by side on wide screens; Streamlit stacks columns full-width on phones)
    st.subheader("Visual inspection")
    v1, v2 = st.columns(2)
    with v1:
        st.image(visuals["detection_overlay"], caption="Input + Grounding DINO detection box", width="stretch")
    with v2:
        if visuals.get("segmentation_overlay") is not None:
            st.image(visuals["segmentation_overlay"],
                     caption=f"Phase 2 segmentation mask — {visuals['segmentation_overlay_source']}", width="stretch")
        else:
            st.info("Segmentation overlay is shown only for accepted inputs.")

    # ---- technical details, coverage, caveats & export (collapsed to keep the phone view short)
    st.subheader("Technical details & downloads")
    s = report.get("spad_estimation")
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
    with st.expander("Pipeline coverage"):
        st.dataframe([{"Module": c["module"], "Status": STATUS_LABEL.get(c["status"], c["status"]),
                       "Evidence / reason": c["evidence"]} for c in report["pipeline_coverage"]],
                     hide_index=True, width="stretch")
    with st.expander("Scientific caveats"):
        st.markdown("\n".join(f"- {c}" for c in report["scientific_caveats"]))
    with st.expander("📥 Download report (.json / .md)"):
        stem = Path(report["input_filename"]).stem or "leaf"
        d1, d2 = st.columns(2)
        d1.download_button("Download report (.json)", report_to_json(report), f"{stem}_leaf_report.json",
                           "application/json", width="stretch")
        d2.download_button("Download report (.md)", report_to_markdown(report), f"{stem}_leaf_report.md",
                           "text/markdown", width="stretch")


def main():
    st.set_page_config(page_title="Leaf Health Analysis", page_icon="🍃", layout="wide", initial_sidebar_state="auto")
    st.markdown(MOBILE_CSS, unsafe_allow_html=True)
    st.title("🍃 Leaf Health Analysis")
    st.caption("Leaf detection → real-leaf validation → SPAD chlorophyll estimate → coffee-leaf stress classification "
               "(BRACOL) → grounded remedy lookup. Coffee leaves photographed on light neutral paper. SPAD is never "
               "turned into a health or nutrient verdict.")

    samples = sample_images()
    up, cam = render_input(samples)
    use_crop, device, use_health = render_options()
    render_phone_access()
    render_sidebar(samples)

    source, key = select_source(up, cam, use_crop, device, use_health)
    if source is None:
        st.info("Upload a leaf photo, take one with your phone camera, or pick a sample to start.")
        return

    if st.session_state.get("result_key") != key:
        with st.spinner("Analysing leaf…"):
            try:
                st.session_state["result"] = run_analysis(source, use_crop, device, use_health)
                st.session_state["result_key"] = key
            except Exception as e:  # unreadable image etc.
                st.session_state.pop("result_key", None)
                st.error(f"Could not analyse this image: {e}")
                return
    render_report(*st.session_state["result"])


if __name__ == "__main__":
    main()
