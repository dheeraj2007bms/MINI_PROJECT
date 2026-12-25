"""Mobile / LAN UI: QR helpers, the phone launcher script and the responsive Streamlit layout.

Pure UI/convenience layer: these tests also pin every frozen model, split, pipeline and test file so the
mobile work provably changed none of them. Never unlocks any test split.
"""

from __future__ import annotations

import ast
import hashlib
import ipaddress
import py_compile
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from leaf_health.config import PROJECT_ROOT
from leaf_health.pipeline import lan_qr as Q
from leaf_health.validation import leaf_detector as D
from leaf_health.validation import leaf_validator as V

APP = PROJECT_ROOT / "app" / "streamlit_app.py"
LAUNCHER = PROJECT_ROOT / "scripts" / "run_mobile_ui.py"
URL = "http://192.168.1.23:8501"
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
HAS_SAMPLES_AND_WEIGHTS = (PROJECT_ROOT / "models/bracol_health_best.pt").exists() and all(
    (HF_HUB / f"models--{m.replace('/', '--')}").exists() for m in (D.MODEL_ID, V.MODEL_ID))


def sha(p) -> str:
    return hashlib.sha256((PROJECT_ROOT / p).read_bytes()).hexdigest()


def _decode(img: np.ndarray) -> str:
    text, _, _ = cv2.QRCodeDetector().detectAndDecode(img)
    return text


# ---------------------------------------------------------------- lan_qr

def test_get_lan_ip_returns_usable_ipv4():
    ip = Q.get_lan_ip()
    a = ipaddress.IPv4Address(ip)
    assert ip == Q.LOOPBACK or not (a.is_unspecified or a.is_multicast or a.is_link_local)


def test_get_lan_ip_offline_falls_back_to_loopback(monkeypatch):
    monkeypatch.setattr(Q, "_probe", lambda t: None)
    monkeypatch.setattr(Q.socket, "gethostbyname_ex", lambda h: (_ for _ in ()).throw(OSError("offline")))
    assert Q.get_lan_ip() == "127.0.0.1"


def test_get_lan_ip_prefers_private_lan_over_vpn(monkeypatch):
    monkeypatch.setattr(Q, "_probe", lambda t: {"8.8.8.8": "100.101.5.6", "192.168.1.1": "192.168.1.42"}.get(t))
    monkeypatch.setattr(Q.socket, "gethostbyname_ex", lambda h: (h, [], ["127.0.0.1"]))
    assert Q.get_lan_ip() == "192.168.1.42"


def test_build_lan_url():
    assert Q.build_lan_url(8501, "192.168.1.23") == URL
    assert Q.build_lan_url(ip="10.0.0.5") == "http://10.0.0.5:8501"
    assert Q.build_lan_url(8443, "10.0.0.5", scheme="https") == "https://10.0.0.5:8443"
    assert Q.build_lan_url(8600).endswith(":8600") and Q.build_lan_url(8600).startswith("http://")
    for bad in (0, 70000, "8501"):
        with pytest.raises(ValueError):
            Q.build_lan_url(bad, "10.0.0.5")
    with pytest.raises(ValueError):
        Q.build_lan_url(8501, "10.0.0.5", scheme="ftp")


def test_terminal_qr_is_half_block_text_and_decodes():
    plain = Q.render_terminal_qr(URL, ansi=False)
    lines = plain.splitlines()
    assert set(plain) <= set("█▀▄ \n") and len({len(ln) for ln in lines}) == 1 and len(lines) > 10
    assert lines[0].strip() == "" and lines[1].strip() == "" and all(ln[:4] == "    " for ln in lines)  # 4-module quiet zone
    colored = Q.render_terminal_qr(URL)
    assert all(ln.startswith("\x1b[30;107m") and ln.endswith("\x1b[0m") for ln in colored.splitlines())
    # rebuild the module matrix from the glyphs (dark = black) and decode it with OpenCV
    top = {"█": 1, "▀": 1, "▄": 0, " ": 0}
    bot = {"█": 1, "▀": 0, "▄": 1, " ": 0}
    rows = [r for ln in lines for r in ([top[c] for c in ln], [bot[c] for c in ln])]
    img = np.where(np.array(rows, np.uint8) == 1, 0, 255).astype(np.uint8)
    img = cv2.copyMakeBorder(cv2.resize(img, None, fx=10, fy=10, interpolation=cv2.INTER_NEAREST),
                             40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    assert _decode(img) == URL


def test_qr_png_bytes_valid_and_decodes():
    png = Q.render_qr_png_bytes(URL)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert img is not None and _decode(img) == URL
    with pytest.raises(ValueError):
        Q.render_qr_png_bytes("")


def test_lan_qr_imports_no_heavy_libraries():
    code = ("import sys; sys.path.insert(0, 'src'); import leaf_health.pipeline.lan_qr as q; "
            "q.render_qr_png_bytes('http://10.0.0.1:8501'); q.render_terminal_qr('x'); "
            "print(sorted(m for m in ('torch', 'transformers', 'cv2', 'streamlit', 'numpy', 'PIL') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=PROJECT_ROOT,
                         env={"PATH": "/usr/bin:/bin"}, timeout=60)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "[]"


# ---------------------------------------------------------------- launcher script

def _launch(*args, timeout=60):
    return subprocess.run([sys.executable, str(LAUNCHER), *args], capture_output=True, text=True,
                          cwd=PROJECT_ROOT, timeout=timeout)


def test_launcher_help():
    out = _launch("--help")
    assert out.returncode == 0
    for opt in ("--port", "--host", "--online", "--dry-run", "--ssl-cert", "--no-qr-window"):
        assert opt in out.stdout


def test_launcher_dry_run_prints_url_qr_and_command_without_serving():
    out = _launch("--dry-run", "--port", "8597", "--ip", "192.168.1.23")
    assert out.returncode == 0, out.stderr
    s = out.stdout
    assert "http://192.168.1.23:8597" in s and "█" in s and "SAME Wi-Fi" in s and "Firewall" in s
    assert "HF_HUB_OFFLINE=1" in s and "Dry run" in s
    assert "app/streamlit_app.py --server.address 0.0.0.0 --server.port 8597 --server.headless true" in s


def test_launcher_arguments_env_and_errors(monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_mobile_ui", LAUNCHER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    a = m.parse_args([])
    assert (a.port, a.host, a.online, a.dry_run) == (8501, "0.0.0.0", False, False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    assert m.build_env(a)["HF_HUB_OFFLINE"] == "1"
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert "HF_HUB_OFFLINE" not in m.build_env(m.parse_args(["--online"]))
    cmd = m.build_command(m.parse_args(["--port", "9000", "--host", "127.0.0.1"]))
    assert cmd[1:3] == ["run", str(APP)] and cmd[cmd.index("--server.port") + 1] == "9000"
    assert cmd[cmd.index("--server.address") + 1] == "127.0.0.1" and "--server.sslCertFile" not in cmd
    monkeypatch.setattr(m.subprocess, "run", lambda *a, **k: None)         # never pop a real Preview window
    monkeypatch.setattr(m.sys, "platform", "darwin")
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        f = m.open_qr_window("http://192.168.1.23:8501", td)
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        assert img is not None and _decode(img) == "http://192.168.1.23:8501"
    assert "this Mac only" in m.banner(m.parse_args(["--host", "127.0.0.1", "--no-qr"]), "http://x:1")
    for bad in (["--port", "0"], ["--ssl-cert", str(APP)], ["--ssl-cert", "nope.pem", "--ssl-key", "nope.pem"]):
        with pytest.raises(SystemExit):
            m.parse_args(bad)


# ---------------------------------------------------------------- app

def test_app_compiles_keeps_main_guard_and_never_unlocks_tests():
    py_compile.compile(str(APP), doraise=True)
    py_compile.compile(str(LAUNCHER), doraise=True)
    src = APP.read_text()
    tree = ast.parse(src)
    assert [n for n in tree.body if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test)]
    for f in (APP, LAUNCHER, PROJECT_ROOT / "src/leaf_health/pipeline/lan_qr.py"):
        t = f.read_text()
        assert "allow_test" not in t and "allow_bracol_test" not in t, f.name
        kws = [k.arg for n in ast.walk(ast.parse(t)) if isinstance(n, ast.Call) for k in n.keywords]
        assert "allow_test" not in kws and "allow_bracol_test" not in kws, f.name
    assert "@st.cache_resource" in src and "TemporaryDirectory" in src and "HF_HUB_OFFLINE" in src
    assert 'st.camera_input("Capture leaf photo"' in src and "leaf_health.remedies" not in src


def test_app_initial_render_mobile_input_card():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert at.radio[0].options == ["📤 Upload photo", "📷 Take photo", "🍃 Sample leaves"]
    assert at.radio[0].value == "📤 Upload photo"
    assert any("Upload a leaf photo" in i.value for i in at.info)
    assert len(at.toggle) == 2 and at.toggle[0].value is False and at.selectbox[0].value == "cpu"
    labels = [e.label for e in at.expander]
    assert "⚙️ Analysis options" in labels and labels.count("📱 Open on phone (QR code)") == 2
    assert any("http" in c.value and ":" in c.value for c in at.code)          # LAN URL shown as text
    assert len(at.sidebar.button) == len(at.button)                            # samples only in sidebar initially

    at.radio[0].set_value("📷 Take photo").run()
    assert not at.exception and at.get("camera_input")[0].label == "Capture leaf photo"
    at.radio[0].set_value("🍃 Sample leaves").run()
    assert not at.exception
    assert [b.key for b in at.button if b.key.startswith("main_")] == \
        [f"main_sample_{s}" for s in ("cof_1", "cof_2")][:len(at.sidebar.button)]


@pytest.mark.dataset
@pytest.mark.skipif(not HAS_SAMPLES_AND_WEIGHTS, reason="weights / BRACOL checkpoint not present")
def test_app_main_page_sample_flow_mobile_order():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    at.radio[0].set_value("🍃 Sample leaves").run()
    at.button(key="main_sample_cof_1").click().run()                 # coffee TRAIN leaf, main-page button
    assert not at.exception and "Accepted" in at.success[0].value
    assert at.metric[0].label.startswith("Estimated SPAD") and at.metric[0].value not in ("—", "")
    assert at.metric[1].label == "Predicted class"
    heads = [h.value for h in at.subheader]
    order = ["Remedy & management advisory", "Coffee leaf stress classification (BRACOL)",
             "Visual inspection", "Technical details & downloads"]
    assert [h for h in heads if h in order] == order                 # actionable advice before diagnostics
    labels = [e.label for e in at.expander]
    for lab in ("Detection details (Grounding DINO)", "Validation details (SigLIP prompt scores & margin)",
                "SPAD QC flags", "Pipeline coverage", "Scientific caveats", "📥 Download report (.json / .md)"):
        assert lab in labels
    # the sidebar sample button still works and the same cached result is reused
    at.button(key="sb_sample_cof_1").click().run()
    assert not at.exception and "Accepted" in at.success[0].value


# ---------------------------------------------------------------- frozen artefacts (state reviewed before this step)

FROZEN_SHA256 = {
    "src/leaf_health/models/__init__.py": "28535c3b7c399baa4de6d6e237f7408f64085de5e8a1813b14bf4dc96b6184be",
    "src/leaf_health/models/cnn.py": "02d768b6b6eb7e9109cf213c5e2a5d7ee8a7ad0ec0d985cf5506808b32b49831",
    "src/leaf_health/models/data.py": "b12bf5c74d222b4b5036812ebba26e82b77173a9e1d6767ec11db084bc58ce1a",
    "src/leaf_health/models/metrics.py": "1238ac7f3bc698e2607a19cb824c70f6847f0bd47a5113dcc1922b9fc0bce0ba",
    "src/leaf_health/models/predict.py": "782194dbdcd3dda7257156fc9f41806915e665f187e562b3b48c57b209a1d695",
    "src/leaf_health/models/tabular.py": "a6367fc5d246ec76430eb833040ecfb613cf12ee15dba021fa58fb17f8c75666",
    "src/leaf_health/preprocessing/__init__.py": "84175f5192926e4947c65757b834dc825fe2f02599b57a6e5a5ab47e055231d5",
    "src/leaf_health/preprocessing/io.py": "3e46d8e820f9530447ae0ed65ca93f06ffc7f8bc2e30082083b31de4babf13b3",
    "src/leaf_health/preprocessing/segmentation.py": "01bb418ffbb3624adc29a476ad5c9a04eadfcb2891b754fa7a3f52702952bf7c",
    "src/leaf_health/validation/__init__.py": "d7fda886890d163d525a73dfe71f5345546d488891ea58038201f8174d24c66c",
    "src/leaf_health/validation/gated_spad.py": "fd24951e0b2770adf618ef20ced8c57cd76f0a12e179e0d0b5a3123aa1896472",
    "src/leaf_health/validation/leaf_detector.py": "5c1b98db22d2783df5b0ebb28b103a45fd06020790bf9cf24dfb3e00a115aec4",
    "src/leaf_health/validation/leaf_validator.py": "7dd75a069678fa762d9f5e4b87d75bd35e5154b109943682992d90eaf69d886e",
    "src/leaf_health/data/__init__.py": "a4f84c562ee3943c1755604f9be3c2461ac6b97f73a5aa4d4e8759b7a9c99f23",
    "src/leaf_health/data/bracol.py": "16e6771abb16f48b77c0580b5962770142825b63777fb5a22cd2845319deb7fc",
    "src/leaf_health/data/coffee.py": "7f8d3093eae6b852228f9ff5c5eb681f4f334027c0814292b5537bf68c0f0a6c",
    "src/leaf_health/data/hashing.py": "b3b0cb69424fa93b0091ad5814823cbed03013f0b3fa7f087d6263ddd33cf2e0",
    "src/leaf_health/data/near_duplicates.py": "e5a12037bbaba51bd7a07efa4b2054e864ca6ee1f027f200e123634ab56634fc",
    "src/leaf_health/data/splits.py": "de22f07b7cba7c59b97a8d3afccdfdb13453630072504360cb1dd461a7255413",
    "src/leaf_health/health/__init__.py": "e890f368af62ba3b15f97e5350f911d92d42c818f37ebfe71c335c1776363352",
    "src/leaf_health/health/dataset.py": "e90e4a2f6fa66741a223ec61ae4eedc0fa1e999248783b45b773a19b04d44a43",
    "src/leaf_health/health/predict.py": "2297af11bab9b0f68e7a3024fb6e43a43e3256154e94b0078ac941472dbdc153",
    "src/leaf_health/health/train.py": "af7cf97f42c191e78d939c2ae43a0a7f77da454fd610e69e7f35825da059389c",
    "src/leaf_health/remedies/__init__.py": "12b0c366a846e43eee7ec263a9d9667196c2fffb9a51f7dad986c099cbf3d53d",
    "src/leaf_health/remedies/lookup.py": "ae84bdb58291152a998119189a88a418225c0517f63775ca81689790b60fdc31",
    "src/leaf_health/features/__init__.py": "2815b4a44fe494b43de3cddb1700356d293e71ea2044f06d3576f2ba60319fd3",
    "src/leaf_health/features/color.py": "57b6c4ef0b75ebf5848f808701307c0cacd5eacf2360adbbdd75c747a6d2df5d",
    "src/leaf_health/features/pipeline.py": "31eed1e9a9a545f9b7ccd577977762344663ea12f9b55cad82a5c9c5bbe3ef04",
    "src/leaf_health/features/texture.py": "bb0d6db1f461593a515598fcea4f1193ca6fe65dcf230128093dd274db2c2562",
    "src/leaf_health/remedies/knowledge_base.json": "3290614cb0323cc89f3bdb9c062e177c2ed7310c457a2197f6b8dd812424c0de",
    "src/leaf_health/config.py": "b3328411247fa2017a048f7ebe999038192c4ece96f4b9b80df0e7942359db61",
    "src/leaf_health/pipeline/__init__.py": "9d5dd207048592641c6cf5f9aecca22c31d59cf506ecd5e9ce2763637eb30121",
    "src/leaf_health/pipeline/report.py": "a1528a0fe0b592aae1ca6a0ced87902182de1025a1532120cb71021bfcb2cd67",
    "src/leaf_health/pipeline/visuals.py": "6c61f5e93878aa51de86e045d20aeeda5639c3cea68a460e49cc9a261ea2e114",
    "models/bracol_health_best.pt": "f0288ff2e4e68fb1d3c478c74715aeb5a4285ba8dcb84c9b2f8501f67b66abf0",
    "models/bracol_health_candidate.json": "cb5ab0d920a95ab87a57dafc44612616ccd8bd3c4444088987cdc2d98652f27a",
    "models/cnn_resnet18_best_val_ckpt.pt": "219283a43dfaa65ac1f23354408596f1e5a0325feef93b3c367457f607f0fc77",
    "models/cnn_resnet18_fixed_epoch.json": "5cd3aaeba42bfa38c3c23fac2581ee6a91cd1f636e05a63bc1dd86be1ecab24b",
    "models/cnn_resnet18_fixed_epoch.pt": "439591387d1332eb35600a2e680df6e00555154b7efa264be889983c2ed93e75",
    "models/extra_trees.json": "1a4f2414c644cee41e156e77cff72501b378b4cb0c129b3e8b7ba939b8b663aa",
    "models/spad_candidate.json": "2506964e7fd82251b9ef892cfb3c6131a05b914c806438fe57c57886dc833825",
    "models/svr_rbf.json": "e24378f3ba82e415703bb9f69faf41475b78649b3883daa7c121e776fdd3ccb0",
    "models/tabular_dummy_mean.joblib": "5b25a48d23706b5100927ccc47efb3ee855cfca00aced07f95e15cfd869ad46b",
    "models/tabular_elasticnet.joblib": "cfef597ad3ea072df316f5427e493f0985e47fc63906a9b7771ba99a99535ae8",
    "models/tabular_extra_trees.joblib": "7b53a5854398516de7e2ded4d9bb8200f415540a87e6e10eab6bf0b8800d8120",
    "models/tabular_hist_gbr.joblib": "cf53cb44055ffaf7eac1a99cae9eed86957f745aac965a698bac464960ec28e1",
    "models/tabular_random_forest.joblib": "185184c21e5bc197eb53b36ce1635cc96f762f039ecac5d033fb8b7206747cd1",
    "models/tabular_ridge.joblib": "01051a3e796207ed7ce3ee178bc272b1246c9e1e1807285b054c5c0a7782d506",
    "models/tabular_svr_rbf.joblib": "db1955d3221084a5a49f29a0bd0a2adf5f15c48e2bf3d9e5f10b80ddec06482a",
    "data/processed/.gitkeep": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "data/processed/bracol_splits.csv": "06987f1739cec4d3b87412c15f4b37b798bd634cc9cca76081e11d6be8f4e590",
    "data/processed/bracol_splits.meta.json": "e8d991da805223485cbe7016c67fc0c376dfec7f7ff4e1134267ad87e2b6619d",
    "data/processed/coffee_features.csv": "a1afc28c90989df2080caab3ef9fd509dc92ddb21f08e0e7010ed7ce73f8d21a",
    "data/processed/coffee_features.meta.json": "0b909af344e2c537ccaf97f587e9034a1342d8b8f79baec5f421f901634782f6",
    "data/processed/coffee_splits.csv": "3f3370683c1d296fdbff97e2c3cefa7467d0e87537d0224262e07a0bf0a4f750",
    "data/processed/coffee_splits.meta.json": "e6df02caea0a1a1edde55b58a97ab77cf83b544d371de2afe86f2000fc21b962",
    "scripts/phase2_01_audit.py": "93cc60db0098ee9619addb25b3c351927e50450514d7db9e56f0f9ecf8bdb775",
    "scripts/phase2_02_segmentation_qc.py": "d9a8994e09628b057751e33deeb079bd9b60cca424d806609d832de504dfb58e",
    "scripts/phase2_03_near_duplicates.py": "dd45821a9918437e7c58059fc0771cc3ef33803a60a7060601d10d9f24a29721",
    "scripts/phase2_04_splits.py": "fa74c2897d17bfe015427406fe8528e37ed086a451560ec861e5ba383b90d358",
    "scripts/phase2_05_features.py": "0bd995b877d4f94943f42ef56a3091837f33ea9a4b423cdca1ce1ee9eee8a713",
    "scripts/phase3_01_tabular.py": "f4dfb2ba73c6775608e6c98845210f378c895f3875d90a6c2e620caf300b3306",
    "scripts/phase3_02_cnn.py": "5f2f91979ded314b50adf2db3fdf84ae2b3b425d6335d2188f5e9ed58c56d752",
    "scripts/phase3_03_analysis.py": "a7a6de6459257580cd6e4c43db2174364078c09e70a62fb6c479e8ae46e9490e",
    "scripts/phase3_04_package.py": "b9f74320b597bb388af86aba4545d46fbdca33724700d2658547bbe24aaa442e",
    "scripts/phase3b_test_eval.py": "e697ccfd5424da21e65dd622941cc2e719461cd239168e3e9f85b3a9e2db52af",
    "scripts/phase4a_calibrate_validator.py": "40d1c2e3a072e2cf62b94a572eebf15237584a3c8d5f84aadc5627fca395df95",
    "scripts/phase4a_eval_gate.py": "b72186c8c46ac9dc4dc858d333fca57eb64b14ac75d5a2e171bd5aa5b12f238b",
    "scripts/phase4b_01_bracol_audit_split.py": "71fc979892a6cb252700c493bcab874056ecd4e0bd652e2b67cee002351abade",
    "scripts/phase4b_02_train_bracol.py": "89e6e61ec90d78cf6ca2f52daa25c9e42a5db536ff0701e59de55e98ddb152d8",
    "scripts/phase4b_03_bracol_test_eval.py": "72cacc4ffd8dfe05539170e6a85c0b9ff7e2e459835905384a2d768210b4b30b",
    "tests/test_phase2_data_copy.py": "d563c59c10bbdd4029b313a59b45ab92fac1af548abc98ee898eb655e3337ca8",
    "tests/test_phase3_spad.py": "44e9908d9a2b46bd8aa4a7ddb0d719c3411bd20f6dcf8de54eec3839904f5b2d",
    "tests/test_phase3b_test_eval.py": "c607e0655902f9a0a203dd222f66762e6689ecc99382cac5d2e8d38c9e840d13",
    "tests/test_phase4a_gate.py": "a69b94ad7999d35aba189c2f89cde98b3e8419c19e09641c7ad9e2811561ab0b",
    "tests/test_phase4b_bracol_integration.py": "fa1b6a58d6dfaf4ec8eafefa1a12f722d308224a0357723d42b89aab2717ddd3",
    "tests/test_phase5_pipeline.py": "6ea266cc3106ba06986dc0d66a6e5db5e9ec6801740dab6170a29959d8939b7f",
    "tests/test_phase5_remedies.py": "5fc70c221f198c068e9d684012fa107ef035a345897803f722f7a7362ff03bdf",
}


def test_frozen_models_splits_pipeline_scripts_and_tests_unchanged():
    present = {p: v for p, v in FROZEN_SHA256.items() if (PROJECT_ROOT / p).exists()}
    assert len(present) >= len(FROZEN_SHA256) - 5          # only git-ignored checkpoints may be absent elsewhere
    assert {p: sha(p) for p in present} == present
