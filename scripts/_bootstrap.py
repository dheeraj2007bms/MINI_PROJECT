"""Make ``src/`` importable when running scripts directly and force a headless plot backend."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

AUDIT_DIR = ROOT / "reports" / "phase2_audit"
PROCESSED_DIR = ROOT / "data" / "processed"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
