# Mobile / LAN UI Report

Goal: open the existing Streamlit app in a phone browser over local Wi-Fi via a QR code, and make
`app/streamlit_app.py` comfortable on 375–430 px screens without changing any model, split, gate threshold,
pipeline module or scientific caveat. **Status: implemented; the app hash pin is updated to the reviewed mobile version.**

## 1. Launch

```bash
cd ~/Documents/leaf_health_system
.venv/bin/python scripts/run_mobile_ui.py              # offline (HF_HUB_OFFLINE=1), 0.0.0.0:8501
```

The terminal prints the phone URL (`http://<Mac-LAN-IP>:8501`) and a QR code (black on white ANSI, so it scans on
light and dark Terminal themes). Scan it with the phone camera.

| Option | Default | Meaning |
|---|---|---|
| `--port` | `8501` | server port |
| `--host` | `0.0.0.0` | bind address (`127.0.0.1` = this Mac only; the banner warns) |
| `--ip` | auto | LAN IP to advertise if auto-detection picks the wrong interface (e.g. VPN) |
| `--online` | off | allow Hugging Face Hub network access (default keeps `HF_HUB_OFFLINE=1`) |
| `--ssl-cert` / `--ssl-key` | — | serve over HTTPS (needed only for the live in-page camera, §3) |
| `--no-qr` | — | skip the terminal QR |
| `--dry-run` | — | print URL, QR and the exact `streamlit run` command, start nothing |

It runs `.venv/bin/streamlit run app/streamlit_app.py --server.address <host> --server.port <port> --server.headless true --browser.gatherUsageStats false`.
Ctrl+C reaches Streamlit through the process group. The launcher waits for it to exit (then SIGTERM/SIGKILL fallbacks) and prints "Server stopped."

**QR not recognised (e.g. by Google Lens)?** The launcher also opens the QR as a pixel-exact PNG in Preview
(`--no-qr-window` disables this). Scan that window instead of the Terminal text, whose line spacing can leave gaps
between the text rows. The terminal QR now has the standard 4-module quiet zone (it was 2). As a last resort, type the
printed URL into the phone browser.

**Requirements:** the phone and the Mac must be on the **same Wi-Fi**. Guest or "client isolation" networks block
device-to-device traffic. If macOS asks whether Python may accept incoming connections, click **Allow**
(System Settings → Network → Firewall → Options).

The URL and QR are also available inside the app: **📱 Open on phone (QR code)**, on the main page and in the sidebar.
Under a plain `streamlit run` this shows the same LAN URL (Streamlit listens on all interfaces by default). If the
server is bound to localhost, it warns instead.

## 2. What changed

| File | Change |
|---|---|
| `src/leaf_health/pipeline/lan_qr.py` (new) | `get_lan_ip()`, `build_lan_url()`, `render_terminal_qr()`, `render_qr_png_bytes()`; stdlib + lazily imported `segno` only |
| `scripts/run_mobile_ui.py` (new) | launcher above |
| `app/streamlit_app.py` | responsive layout (below); same models, caching, temp-file cleanup, offline flag, `__main__` guard |
| `tests/test_mobile_ui_qr.py` (new) | 14 tests |
| `requirements.txt`, `requirements-lock.txt` | `+ segno==1.6.6` (pure Python, zero dependencies, 576 KB). `pip freeze` diff before/after: only this added line; no existing version changed |

No existing files under `src/leaf_health/pipeline/` were edited (only the new module was added). The existing
`pipeline/*.py` glob tests scan it and pass.

**App layout (top → bottom):**
1. **Input card (main page):** radio `📤 Upload photo | 📷 Take photo | 🍃 Sample leaves`.
   Upload = `st.file_uploader` (jpg/jpeg/png/webp). Take photo = `st.camera_input("Capture leaf photo")`, rendered only when selected so the camera is never requested on page load. Samples = `cof_1`, `cof_2` (TRAIN only, checked against the split manifest as before). The most recent input wins (upload, capture or sample).
2. **⚙️ Analysis options** expander (crop toggle, device, BRACOL toggle, HF offline status) and **📱 Open on phone**.
3. **Summary:** Accepted/Rejected banner, then two metrics (SPAD | Predicted class) that stack on phones. CSS makes metric values wrap instead of truncating. SPAD error/QC captions, advisories and the SPAD interpretation note follow.
4. **Remedy & management advisory:** safety disclaimer first, then tabs Cultural / Scouting / Management / Sources.
5. **Coffee leaf stress classification (BRACOL):** probability table, locked-test benchmark, domain note ("no annotated symptom is not a verified healthy verdict"), caveats.
6. **Visual inspection:** side by side on desktop; Streamlit stacks the columns full width on phones (`width="stretch"`, the Streamlit 1.67 replacement for the deprecated `use_container_width=True`).
7. **Technical details & downloads:** expanders for Detection JSON, SigLIP scores, SPAD QC, Pipeline coverage, Scientific caveats, and `.json`/`.md` downloads.
8. **Sidebar:** sample buttons and the phone/QR expander.

**Deviation from the request:** the option widgets now exist **once**, on the main page, not mirrored in the sidebar.
Existing tests require exactly two toggles (`len(at.toggle) == 2`), and Streamlit cannot render the same widget twice.

Small CSS block (layout only): tighter gutters below 640 px, wrapping metric text, 44 px touch targets.

## 3. Phone camera notes

- **Recommended over Wi-Fi: "📤 Upload photo".** On iOS Safari and Android Chrome the file picker offers *Take Photo*
  / *Camera* directly. This works over plain `http://<LAN-IP>`. iOS normally hands JPEG to a jpg/png/webp-restricted
  picker. Not verified on a device.
- **"📷 Take photo" (live `st.camera_input`)** uses `getUserMedia`, which browsers allow only in a *secure context*:
  `https://…` or `http://localhost`. Over `http://192.168.x.x` the phone browser blocks it; the app states this
  under the widget. On the Mac itself (`localhost`) it works. For the live camera on a phone, serve HTTPS with a
  self-signed certificate (kept outside the repo):

  ```bash
  mkdir -p ~/.leaf_health_certs && cd ~/.leaf_health_certs
  IP=$(ipconfig getifaddr en0)
  openssl req -x509 -newkey rsa:2048 -nodes -days 30 -keyout key.pem -out cert.pem \
      -subj "/CN=leaf-health-local" -addext "subjectAltName=IP:$IP"
  cd - && .venv/bin/python scripts/run_mobile_ui.py --ssl-cert ~/.leaf_health_certs/cert.pem --ssl-key ~/.leaf_health_certs/key.pem
  ```
  The phone shows a certificate warning that must be accepted once. **This HTTPS path is untested on a real phone.**
- For in-domain results, photograph one coffee leaf flat on light neutral paper (shown as a hint in the app).
  Other backgrounds go through the same gate and may be rejected or flagged out-of-domain, as on desktop.

## 4. Verification

| Check | Result |
|---|---|
| Baseline before any change | **286 / 286 passed** |
| `tests/test_mobile_ui_qr.py` | **14 / 14 passed**. Covers: LAN IP (real, offline fallback, LAN preferred over VPN); URL building and validation; terminal QR glyphs/ANSI and **OpenCV-decoded back to the URL**; PNG header and OpenCV decode; import isolation (no torch/transformers/cv2/streamlit/numpy/PIL); launcher `--help`, `--dry-run`, argument, env and error checks; app compile, `__main__` guard, no `allow_test`/`allow_bracol_test`; AppTest initial render + camera mode + samples mode; full main-page sample flow with section order; SHA-256 pins of 78 frozen files |
| Full suite after app hash-pin update: `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest` | **300 passed** in 65.36 s |
| Protected paths (`models/`, `data/processed/`, all `src/leaf_health/*`, `scripts/phase*`, `tests/test_phase*`) | SHA-256 snapshot before/after: identical. Only new files plus the one-line lock-file addition |
| Smoke test via launcher, `0.0.0.0:8598` | `GET http://127.0.0.1:8598/` → 200, `GET http://192.168.1.19:8598/` → 200, `/_stcore/health` → 200; process-group SIGINT (Ctrl+C) → exit 0 in 0.4 s, port released, no lingering process |
| Not verified | Rendering on a physical phone (no device available to me); HTTPS camera path |

## 5. App hash-pin resolution

`tests/test_phase5_remedies.py::test_frozen_phase5_pipeline_and_app_unchanged` pins
`app/streamlit_app.py` is pinned to SHA-256
`994cf6d9c9d57a70cbf98322ac59254a3cc9e292d19d14f9bd18fe82b1393696`, the reviewed mobile version.
`tests/test_mobile_ui_qr.py` also pins the updated remedy test file. The full prescribed suite passes:
**300 passed in 65.36 s**.

```
This intentional pin update records the app change. No test set or model was changed during this fix.
