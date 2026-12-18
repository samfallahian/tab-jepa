"""Share benchmark budgets, training positions and held-out rows with TabJEPA."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
import yaml

# The baselines import the project's own metadata loader so that the frame they train
# on is byte-for-byte the frame TabJEPA trains on -- same null tokens, same numeric
# coercion, same column set and order. Reimplementing that would be the single easiest
# way to make the comparison quietly unfair.
from ._paths import BASELINES_ROOT, REPO_ROOT, ensure_tabjepa_importable  # noqa: F401

ensure_tabjepa_importable()

from tabjepa.benchmarks import ROWS
from tabjepa.checkpoint import verified_source
from tabjepa.config import run_input_path
from tabjepa.data.csv_loader import load_csv_dataset
from tabjepa.data.dates import numeric_values
from tabjepa.data.metadata import DatasetMetadata, load_metadata
from tabjepa.evaluate import read_modeled_csv
from tabjepa.evaluation import _normalize_frame
from tabjepa.schema import DatasetSchema
from tabjepa.train import _limit
from tabjepa.train import _split_indices as split_indices

DATASETS = {name: {"config": f"configs/{name}.yaml", "rows": rows} for name, rows in ROWS.items()}


@dataclass(frozen=True)
class Dataset:
    """Everything a baseline needs about one dataset, resolved from its TabJEPA config."""

    name: str
    config_path: Path
    csv_path: Path
    metadata_path: Path
    artifact_dir: Path
    rows: int
    seed: int
    metadata: DatasetMetadata

    @property
    def schema(self) -> DatasetSchema:
        return self.metadata.schema

    @property
    def holdout_path(self) -> Path:
        """The test split TabJEPA wrote. The shared evaluation reference."""
        return self.artifact_dir / "holdout.csv"

    def frame(self) -> pd.DataFrame:
        """The full modeled table, loaded exactly as TabJEPA loads it."""
        return load_csv_dataset(self.csv_path, self.metadata)

    def splits(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """train, validation, test -- the same rows, in the same order, as training."""
        config = _load_yaml(self.config_path)
        if os.environ.get("TABJEPA_RUN"):
            checkpoint = self.artifact_dir / config["output"]["checkpoint_name"]
            split = torch.load(checkpoint, map_location="cpu", weights_only=True)["split"]
            frame, indices = verified_source(split, self.csv_path, self.metadata)
            return tuple(frame.iloc[part].reset_index(drop=True) for part in indices)
        frame = self.frame()
        data = config["data"]
        validation_fraction = float(data["validation_fraction"])
        test_fraction = float(data.get("test_fraction", validation_fraction))
        train_idx, validation_idx, test_idx = split_indices(
            len(frame), validation_fraction, test_fraction, self.seed
        )
        train_idx = _limit(train_idx, data.get("max_train_rows"))
        validation_idx = _limit(validation_idx, data.get("max_validation_rows"))
        test_idx = _limit(test_idx, data.get("max_test_rows"))
        return (
            frame.iloc[train_idx].reset_index(drop=True),
            frame.iloc[validation_idx].reset_index(drop=True),
            frame.iloc[test_idx].reset_index(drop=True),
        )

    def train_frame(self) -> pd.DataFrame:
        """The rows every baseline trains on.

        Note what this is *not*: it excludes the validation split. TabJEPA uses those
        rows only for early stopping and best-epoch restore, never for gradient steps,
        so a baseline that trained on them would have more data than TabJEPA had.
        Baselines needing their own validation data carve it out of this frame.
        """
        frame = self.splits()[0]
        for feature in self.schema.features:
            if feature.is_date:
                frame[feature.name] = numeric_values(frame[feature.name], feature)
        return frame


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_dataset(name: str) -> Dataset:
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset {name!r}. Known: {', '.join(sorted(DATASETS))}")
    entry = DATASETS[name]
    config_path = REPO_ROOT / str(entry["config"])
    run = os.environ.get("TABJEPA_RUN")
    if run:
        config_path = Path(run) / name / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Config for {name!r} not found: {config_path}")
    config = _load_yaml(config_path)
    data = config["data"]
    output = config["output"]
    metadata_path = REPO_ROOT / str(data["metadata_path"])
    csv_path = REPO_ROOT / data["csv_path"]
    if run:
        csv_path = run_input_path(csv_path, Path(run))
        metadata_path = config_path.with_name("metadata.yaml")
    return Dataset(
        name=name,
        config_path=config_path,
        csv_path=csv_path,
        metadata_path=metadata_path,
        artifact_dir=config_path.parent if run else REPO_ROOT / str(output["directory"]),
        rows=int(entry["rows"]),
        seed=int(config.get("seed", 17)),
        metadata=load_metadata(metadata_path),
    )


def verify_against_holdout(dataset: Dataset) -> str:
    """Require parity whenever a holdout is present."""
    path = dataset.holdout_path
    if not path.exists() and not os.environ.get("TABJEPA_RUN"):
        return "Using configured split without archived holdout"
    written = read_modeled_csv(str(path), dataset.metadata)
    test = dataset.splits()[2]
    pd.testing.assert_frame_equal(
        _normalize_frame(test, dataset.schema, "test"),
        _normalize_frame(written, dataset.schema, "holdout"),
        check_dtype=False,
        check_exact=False,
        rtol=1e-14,
        atol=1e-14,
    )
    return f"split parity OK for {dataset.name} ({len(test):,} test rows)"
