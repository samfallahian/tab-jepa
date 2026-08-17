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


def project_path(value: str | Path, config: dict[str, Any] | None = None) -> Path:
    """Resolve a path from a config, relative to the config file's own directory.

    Relative paths used to resolve against the *invocation* directory, so
    ``configs/adult.yaml`` -- whose `data.csv_path` is `data/adults.csv` -- only worked
    when the command was run from the repository root. `load_config` has always
    recorded `_config_path`; this reads it. Absolute paths and calls without a config
    behave exactly as before.
    """

    path = Path(value).expanduser()
    if path.is_absolute() or config is None:
        return path.resolve()
    config_path = config.get("_config_path")
    if not config_path:
        return path.resolve()
    # The config lives in e.g. <repo>/configs/, and its paths are written relative to
    # the project root that contains it.
    root = Path(str(config_path)).resolve().parent.parent
    candidate = (root / path).resolve()
    if candidate.exists():
        return candidate
    invocation = path.resolve()
    return invocation if invocation.exists() else candidate
