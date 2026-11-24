"""External datasets are present and readable at the configured (original) locations."""

import os

import pytest

from leaf_health.config import get_dataset

pytestmark = pytest.mark.dataset


def _readable_file(p):
    assert p.is_file(), f"Missing file: {p}"
    assert os.access(p, os.R_OK), f"Not readable: {p}"


def _readable_dir(p):
    assert p.is_dir(), f"Missing directory: {p}"
    assert os.access(p, os.R_OK | os.X_OK), f"Not readable: {p}"


def test_coffee_paths_accessible():
    cfg = get_dataset("coffee")
    _readable_dir(cfg.root)
    _readable_dir(cfg.path("images_dir"))
    _readable_file(cfg.path("labels_file"))


def test_coffee_image_count():
    cfg = get_dataset("coffee")
    jpgs = [p for p in cfg.path("images_dir").iterdir() if p.suffix.lower() == ".jpg"]
    assert len(jpgs) == cfg["expected_count"]


def test_coffee_images_are_decodable_headers():
    """Open every image header (no full decode) to catch truncated/corrupt files."""
    from PIL import Image

    cfg = get_dataset("coffee")
    bad = []
    for p in sorted(cfg.path("images_dir").glob("*.jpg")):
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception as exc:  # noqa: BLE001
            bad.append((p.name, repr(exc)))
    assert not bad, f"Unreadable images: {bad[:5]}"


def test_coffee_sample_image_full_decode_with_opencv():
    import cv2
    import numpy as np

    cfg = get_dataset("coffee")
    p = cfg.path("images_dir") / "cof_1.jpg"
    # np.fromfile + imdecode is robust to unusual characters (e.g. trailing spaces) in paths.
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.ndim == 3 and img.shape[2] == 3


def test_maize_spectral_paths_accessible():
    cfg = get_dataset("maize_spectral")
    _readable_dir(cfg.root)
    _readable_dir(cfg.path("r1_dir"))
    _readable_file(cfg.path("r1_spad_file"))
    _readable_file(cfg.path("vegetative_file"))
    assert len(list(cfg.path("r1_dir").rglob("*.txt"))) > 0


def test_wheat_images_accessible():
    cfg = get_dataset("wheat_images")
    _readable_dir(cfg.path("images_dir"))
    assert any(p.suffix.lower() == ".jpg" for p in cfg.path("images_dir").iterdir())


def test_coffee_original_accessible():
    cfg = get_dataset("coffee_original")
    _readable_dir(cfg.path("images_dir"))
    _readable_file(cfg.path("labels_file"))


def test_coffee_copy_matches_original():
    """The in-project working copy must be identical to the untouched original:
    same filenames + sizes for all images, and byte-identical coffee.xlsx."""
    import hashlib

    copy, orig = get_dataset("coffee"), get_dataset("coffee_original")

    def listing(d):
        return {p.name: p.stat().st_size for p in d.iterdir() if p.suffix.lower() == ".jpg"}

    assert listing(copy.path("images_dir")) == listing(orig.path("images_dir"))

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    assert sha(copy.path("labels_file")) == sha(orig.path("labels_file"))
