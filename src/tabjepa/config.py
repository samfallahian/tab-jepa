"""Configuration loading with explicit defaults and path handling."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and annotate it with its source directory."""

    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise TypeError(f"Configuration root must be a mapping: {config_path}")
    config = deepcopy(loaded)
    config["_config_path"] = str(config_path)
    return config


def project_path(value: str | Path) -> Path:
    """Resolve paths relative to the current project invocation directory."""

    return Path(value).expanduser().resolve()
