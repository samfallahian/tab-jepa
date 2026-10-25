"""Test fixtures that need neither torch nor a trained checkpoint.

Everything in ``tabjepa_studio`` except ``engine.py`` is torch-free, but importing
``tabjepa.<anything>`` executes ``tabjepa/__init__.py``, which imports torch. When torch
is unavailable the package is registered as a bare namespace so its torch-free
submodules (schema, canonical, data.preprocessing) import directly.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(REPO / "src"))

if importlib.util.find_spec("torch") is None and "tabjepa" not in sys.modules:
    shim = types.ModuleType("tabjepa")
    shim.__path__ = [str(REPO / "src" / "tabjepa")]  # type: ignore[attr-defined]
    sys.modules["tabjepa"] = shim

from tabjepa.data.preprocessing import TabularPreprocessor  # noqa: E402
from tabjepa.schema import (  # noqa: E402
    ConstraintSpec,
    DatasetSchema,
    FeatureKind,
    FeatureRole,
    FeatureSpec,
)


def toy_frame(rows: int = 600, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    level = rng.choice(["low", "mid", "high"], size=rows, p=[0.5, 0.3, 0.2])
    flag = rng.choice(["N", "Y"], size=rows, p=[0.4, 0.6])
    detail = np.where(flag == "N", None, rng.choice(["alpha", "beta"], size=rows))
    color = rng.choice(["red", "green", "blue", None], size=rows, p=[0.4, 0.3, 0.2, 0.1])
    return pd.DataFrame(
        {
            "color": color,
            "code": rng.choice([1, 2, 3], size=rows),
            "flag": flag,
            "amount": np.round(rng.lognormal(3.0, 1.0, size=rows), 2),
            "visits": rng.poisson(12, size=rows),
            "level": level,
            "level_num": pd.Series(level).map({"low": 1, "mid": 2, "high": 3}).to_numpy(),
            "detail": detail,
        }
    )


def toy_schema() -> DatasetSchema:
    return DatasetSchema(
        name="toy",
        features=(
            FeatureSpec(
                "color", FeatureKind.CATEGORICAL, nullable=True, transform="vocabulary", missing_values=("unknown",)
            ),
            FeatureSpec("code", FeatureKind.CATEGORICAL, transform="vocabulary", categories=("1", "2", "3")),
            FeatureSpec("flag", FeatureKind.BOOLEAN, transform="vocabulary", categories=("N", "Y")),
            FeatureSpec("amount", FeatureKind.CONTINUOUS, transform="log1p_quantile", lower=0.0, decimal_places=2),
            FeatureSpec("visits", FeatureKind.COUNT, lower=0.0, upper=100.0),
            FeatureSpec("level", FeatureKind.CATEGORICAL, transform="vocabulary", categories=("low", "mid", "high")),
            FeatureSpec(
                "level_num", FeatureKind.COUNT, role=FeatureRole.DERIVED, derived_from="level", lower=1.0, upper=3.0
            ),
            FeatureSpec("detail", FeatureKind.CATEGORICAL, nullable=True, missing_semantics="not_applicable",
                        transform="vocabulary"),
        ),
        constraints=(
            ConstraintSpec(
                "level_mapping",
                "derived_mapping",
                {"source": "level", "target": "level_num", "mapping": {"low": 1, "mid": 2, "high": 3}},
            ),
            ConstraintSpec(
                "no_detail_without_flag",
                "conditional_missing",
                {"if": {"column": "flag", "equals": "N"}, "target": "detail"},
            ),
        ),
    )


@pytest.fixture(scope="session")
def toy_preprocessor() -> TabularPreprocessor:
    return TabularPreprocessor(toy_schema()).fit(toy_frame())


@pytest.fixture()
def toy_reference(toy_preprocessor, tmp_path):
    from tabjepa_studio.reference import Reference

    # No holdout.csv next to this fake checkpoint path -> quantile-grid reference.
    return Reference(toy_preprocessor, tmp_path / "checkpoint.pt")


@pytest.fixture()
def toy_reference_holdout(toy_preprocessor, tmp_path):
    from tabjepa_studio.reference import Reference

    toy_frame(300, seed=9).to_csv(tmp_path / "holdout.csv", index=False)
    return Reference(toy_preprocessor, tmp_path / "checkpoint.pt")


class FakeReport:
    def __init__(self, rows: int):
        self.rows = rows
        self.violations_before_repair = {"level_mapping": 1}
        self.violations_after_repair = {}
        self.repairs = {"level_mapping": 1}
        self.unresolved_hard_violations = {}
        self.rejection_attempts = 0


class FakeEngine:
    """Stands in for the torch engine: honours conditions, fills the rest at random.

    It mimics the library's *contract* (columns, row counts, immutable conditions and
    observed cells, index conventions of ``impute``/``complete_rows``) so the job layer
    can be tested end to end without a model.
    """

    def __init__(self, preprocessor: Any):
        self.preprocessor = preprocessor
        self.calls: list[dict[str, Any]] = []

    def generator(self, seed: int) -> np.random.Generator:
        return np.random.default_rng(seed)

    def _random(self, rows: int, generator: np.random.Generator) -> pd.DataFrame:
        from tabjepa_studio.schema_view import numeric_domain

        data: dict[str, Any] = {}
        for feature in self.preprocessor.schema.features:
            if feature.is_numeric:
                domain = numeric_domain(self.preprocessor, feature.name)
                values = generator.uniform(domain["min"], domain["max"], size=rows)
                data[feature.name] = (
                    np.round(values).astype(int) if domain["integer"] else np.round(values, domain["decimals"] or 6)
                )
            else:
                data[feature.name] = generator.choice(list(self.preprocessor.categories(feature.name)), size=rows)
        frame = pd.DataFrame(data)
        frame["level_num"] = frame["level"].map({"low": 1, "mid": 2, "high": 3})
        frame.loc[frame["flag"] == "N", "detail"] = None
        return frame

    def generate(self, loaded, *, conditions, rows, generator, **options):
        self.calls.append({"conditions": conditions, "rows": rows, **options})
        count = rows if rows is not None else len(conditions)
        frame = self._random(count, generator)
        if isinstance(conditions, dict):
            for name, value in conditions.items():
                frame[name] = value
        elif isinstance(conditions, pd.DataFrame):
            for name in conditions.columns:
                frame[name] = conditions[name].to_numpy()
        return frame, FakeReport(count)

    def impute(self, loaded, frame, *, targets, generator, **options):
        self.calls.append({"impute_rows": len(frame), "targets": targets, **options})
        full = self._random(len(frame), generator)
        full.index = frame.index
        for name in frame.columns:
            fill = frame[name].isna() if targets is None or name not in targets else targets[name]
            full[name] = frame[name].where(~fill.to_numpy(), full[name])
        return full, FakeReport(len(frame))

    def complete_rows(self, loaded, frame, *, completions_per_row, targets, generator, **options):
        k = completions_per_row
        expanded = frame.loc[frame.index.repeat(k)]
        expanded_targets = None if targets is None else targets.loc[targets.index.repeat(k)]
        samples, report = self.impute(loaded, expanded.reset_index(drop=True),
                                      targets=None if expanded_targets is None else expanded_targets.reset_index(drop=True),
                                      generator=generator, **options)
        samples.index = pd.MultiIndex.from_arrays(
            (np.repeat(frame.index.to_numpy(), k), np.tile(np.arange(k), len(frame))),
            names=("source_row", "completion"),
        )
        uncertainty = pd.DataFrame(
            {"source_row": frame.index.to_numpy(), "column": "color", "samples": k}
        )
        return samples, uncertainty, report


class FakeLoaded:
    def __init__(self, preprocessor: Any):
        self.preprocessor = preprocessor


@pytest.fixture()
def fake_engine(toy_preprocessor) -> FakeEngine:
    return FakeEngine(toy_preprocessor)


def real_checkpoints() -> list[Path]:
    return sorted((REPO / "artifacts").glob("**/checkpoint.pt"))
