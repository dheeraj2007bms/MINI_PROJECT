"""Configuration loading, including folder names with significant spaces."""

from pathlib import Path

from leaf_health.config import PROJECT_ROOT, dataset_names, get_dataset


def test_all_datasets_configured():
    assert set(dataset_names()) >= {"coffee", "coffee_original", "maize_spectral", "wheat_images"}


def test_coffee_points_to_in_project_copy():
    cfg = get_dataset("coffee")
    assert cfg.root == PROJECT_ROOT / "src" / "leaf_health" / "DATA copy"
    assert cfg.root.is_absolute()
    assert "DATA copy" in cfg.root.parts  # internal space preserved


def test_relative_root_is_anchored_at_project_root_not_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert get_dataset("coffee").root.is_relative_to(PROJECT_ROOT)


def test_original_root_preserves_trailing_space():
    cfg = get_dataset("coffee_original")
    parts = cfg.root.parts
    assert "Mini project " in parts, f"Trailing space lost: {parts}"
    assert "Mini project" not in parts


def test_home_is_expanded():
    cfg = get_dataset("coffee_original")
    assert cfg.root.is_absolute()
    assert str(cfg.root).startswith(str(Path.home()))


def test_unverified_fields_are_explicit():
    cfg = get_dataset("coffee")
    assert cfg["health_label_mapping"] == "UNVERIFIED"
    for name in dataset_names():
        assert get_dataset(name)["licence"] == "PENDING_VERIFICATION"


def test_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("LEAF_DATASET_COFFEE_ROOT", str(tmp_path))
    assert get_dataset("coffee").root == tmp_path


def test_gitignore_excludes_dataset_copy():
    text = (PROJECT_ROOT / ".gitignore").read_text()
    assert "src/leaf_health/DATA copy/" in text.splitlines()
