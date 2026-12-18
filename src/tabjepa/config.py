"""Configuration loading with explicit defaults and path handling."""

from __future__ import annotations

import argparse
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from tabjepa.data.metadata import load_metadata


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


def run_input_path(recorded: str | Path, run: Path) -> Path:
    """Rebase an archived repo-owned input when a benchmark moved machines."""
    path = Path(recorded).expanduser()
    manifest = run / "run.json"
    if manifest.is_file() and path.is_absolute():
        root = Path(json.loads(manifest.read_text())["repo_root"])
        if path.is_relative_to(root):
            local = Path(__file__).resolve().parents[2] / path.relative_to(root)
            if local.is_file():
                return local
    return path.resolve()


def dataset_config(
    csv_path: str | Path,
    metadata_path: str | Path,
    output_directory: str | Path | None = None,
) -> tuple[dict[str, Any], str]:
    """Bind the default recipe to a dataset using paths from the working directory."""

    template = Path(__file__).with_name("default.yaml")
    if not template.is_file():  # Source checkout or editable install.
        template = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
    config = load_config(template)
    del config["_config_path"]

    metadata = load_metadata(metadata_path)
    name = re.sub(r"[^\w.-]+", "-", metadata.schema.name).strip(".-") or "dataset"
    from tabjepa.matching import matching_blocks

    config["matching"]["blocks"] = [list(b) for b in matching_blocks(metadata.schema)]
    config["data"]["csv_path"] = str(project_path(csv_path))
    config["data"]["metadata_path"] = str(metadata.source_path)
    if output_directory is None:
        output_directory = Path("artifacts") / "models" / name
    config["output"]["directory"] = str(project_path(output_directory))
    return config, name


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a dataset YAML from the default config.")
    parser.add_argument("--csv-path", required=True, help="Path to the dataset CSV")
    parser.add_argument("--metadata-path", required=True, help="Path to the dataset metadata YAML")
    parser.add_argument("--output", help="Config file to create (default: configs/<dataset>.yaml)")
    parser.add_argument(
        "--output-directory",
        help="Training artifact directory (default: artifacts/models/<dataset>)",
    )
    args = parser.parse_args()
    try:
        config, name = dataset_config(args.csv_path, args.metadata_path, args.output_directory)
        destination = project_path(args.output or Path("configs") / f"{name}.yaml")
        contents = yaml.safe_dump(config, sort_keys=False)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf-8") as handle:
            handle.write(contents)
    except FileExistsError as error:
        parser.error(f"{error.filename} already exists. Choose a different --output path.")
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(destination)


if __name__ == "__main__":
    main()
