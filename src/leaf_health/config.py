"""Load project configuration and resolve dataset paths.

Paths are taken verbatim from ``configs/paths.toml``. Whitespace is never stripped,
because one dataset folder ("Mini project ") has a trailing space in its name.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "paths.toml"


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    root: Path
    settings: dict[str, Any]

    def path(self, key: str) -> Path:
        """Resolve a relative-path setting (e.g. ``images_dir``) against the dataset root."""
        return self.root / self.settings[key]

    def __getitem__(self, key: str) -> Any:
        return self.settings[key]


def _expand(raw: str) -> Path:
    # Deliberately no .strip(): trailing spaces in folder names are significant.
    p = Path(os.path.expanduser(raw))
    # Relative paths are anchored at the project root so results don't depend on the CWD.
    return p if p.is_absolute() else PROJECT_ROOT / p


@lru_cache(maxsize=None)
def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def get_dataset(name: str, config_path: Path = DEFAULT_CONFIG) -> DatasetConfig:
    cfg = load_config(config_path)
    try:
        section = dict(cfg["datasets"][name])
    except KeyError as exc:
        raise KeyError(f"Unknown dataset '{name}' in {config_path}") from exc
    env_key = f"LEAF_DATASET_{name.upper()}_ROOT"
    configured_root = section.pop("root")
    root_raw = os.environ.get(env_key, configured_root)
    return DatasetConfig(name=name, root=_expand(root_raw), settings=section)


def dataset_names(config_path: Path = DEFAULT_CONFIG) -> list[str]:
    return list(load_config(config_path)["datasets"])
