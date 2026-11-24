"""The in-project coffee copy (src/leaf_health/DATA copy) is configured, complete and git-ignored."""

import pytest

from leaf_health.config import PROJECT_ROOT, get_dataset
from leaf_health.data.coffee import load_coffee_records

pytestmark = pytest.mark.dataset


def test_data_copy_exact_layout():
    root = get_dataset("coffee").root
    top = sorted(p.name for p in root.iterdir() if p.name != ".DS_Store")
    assert top == ["Images", "Images.zip", "coffee.xlsx"]
    imgs = [p for p in (root / "Images").iterdir() if p.name != ".DS_Store"]
    assert len(imgs) == 425 and all(p.suffix == ".jpg" for p in imgs)


def test_loader_reads_from_data_copy():
    rec = load_coffee_records()
    copy_root = get_dataset("coffee").root
    assert len(rec) == 425
    assert all(p.is_relative_to(copy_root) for p in rec.image_path)


def test_data_copy_inside_repo_is_gitignored():
    lines = (PROJECT_ROOT / ".gitignore").read_text().splitlines()
    assert "src/leaf_health/DATA copy/" in lines
    assert "src/DATA COPY/" in lines
