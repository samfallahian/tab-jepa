"""High-level unconditional and partial-column conditional synthesis."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from tabjepa.constraints import (
    ConstraintEngine,
    conditional_missing_violation,
    derived_mapping_mismatch,
    ordering_violation,
)
from tabjepa.data.dates import date_strings, numeric_values
from tabjepa.data.preprocessing import EncodedTable, TabularPreprocessor
from tabjepa.matching import GenerationReport, PredictiveMatcher
from tabjepa.schema import ValueState


@dataclass(frozen=True)
class ConditionBatch:
    """Encoded partial rows and the cells that must remain unchanged."""

    encoded: EncodedTable
    mask: np.ndarray
    frame: pd.DataFrame


@dataclass(frozen=True)
class ImputationBatch:
    """Encoded incomplete rows with a per-cell observed-context mask."""

    encoded: EncodedTable
    mask: np.ndarray
    frame: pd.DataFrame
    index: pd.Index


@dataclass(frozen=True)
class CompletionResult:
    """Alternative completed rows, per-cell uncertainty, and constraint diagnostics."""

    samples: pd.DataFrame
    uncertainty: pd.DataFrame
    report: GenerationReport


def encode_conditions(
    preprocessor: TabularPreprocessor,
    conditions: Mapping[str, Any] | pd.DataFrame | None = None,
    rows: int | None = None,
) -> ConditionBatch:
    """Validate and encode a fixed mapping or a partial condition dataframe.

    A mapping is broadcast to ``rows`` rows. A dataframe can provide different
    conditions per row; every cell in a present column is a condition, including
    a missing value. Columns omitted from the dataframe are synthesized.
    """

    condition_frame, row_count = _condition_frame(conditions, rows)
    schema = preprocessor.schema
    duplicated = condition_frame.columns[condition_frame.columns.duplicated()].tolist()
    if duplicated:
        raise ValueError(f"Duplicate condition columns: {duplicated}")
    unknown_columns = sorted(set(condition_frame.columns) - set(schema.column_names), key=str)
    if unknown_columns:
        raise ValueError(f"Unknown condition columns: {unknown_columns}")

    _validate_domain_conditions(preprocessor, condition_frame)
    _validate_condition_constraints(preprocessor, condition_frame)
    full_frame = pd.DataFrame(
        {name: pd.Series([pd.NA] * row_count) for name in schema.column_names}
    )
    for name in condition_frame.columns:
        full_frame[name] = condition_frame[name].reset_index(drop=True)

    encoded = preprocessor.transform(full_frame)
    mask = np.zeros_like(encoded.states, dtype=np.bool_)
    for name in condition_frame.columns:
        index = schema.column_names.index(name)
        mask[:, index] = True
        unknown = encoded.states[:, index] == int(ValueState.UNKNOWN)
        if unknown.any():
            bad_values = condition_frame.loc[unknown, name].astype(str).unique().tolist()
            raise ValueError(f"Unknown values for condition column {name!r}: {bad_values}")

    encoded.values[~mask] = 0.0
    encoded.states[~mask] = int(ValueState.ARTIFICIAL_MASK)
    return ConditionBatch(encoded=encoded, mask=mask, frame=condition_frame)


def synthesize(
    matcher: PredictiveMatcher,
    *,
    rows: int | None = None,
    conditions: Mapping[str, Any] | pd.DataFrame | None = None,
    seed: int = 17,
    target_matching: str = "auto",
):
    """Lock supplied cells, including nulls. Auto uses logistic matching for
    unconditional generation with a fully observed binary target alone in the
    last block, and vector matching otherwise.
    """
    batch = encode_conditions(matcher.preprocessor, conditions, rows)
    return matcher.generate(batch, seed, target_matching=target_matching)


def encode_imputation(
    preprocessor: TabularPreprocessor,
    incomplete: pd.DataFrame,
    targets: pd.DataFrame | None = None,
) -> ImputationBatch:
    """Encode observed cells as context and null or omitted cells as model targets.

    ``targets`` overrides which cells are treated as targets. Without it every null is
    one, which conflates two different statements: "I do not know this value, fill it
    in" and "this value is genuinely absent". For a column whose
    ``missing_semantics`` is ``not_collected`` -- ``occupation`` in
    ``metadata/adult.yaml`` -- the second is real information, and treating it as a
    request to invent a value destroys it on round-trip. Passing an explicit mask lets
    a caller condition on absence instead: the cell keeps its ``NATURAL_MISSING``
    state and is fed to the encoder as context.

    Columns omitted from ``incomplete`` are always targets; there is nothing to
    condition on.
    """

    if not isinstance(incomplete, pd.DataFrame):
        raise TypeError("incomplete must be a dataframe")
    if len(incomplete) == 0 or len(incomplete.columns) == 0:
        raise ValueError("incomplete dataframe must contain at least one row and one column")
    duplicated = incomplete.columns[incomplete.columns.duplicated()].tolist()
    if duplicated:
        raise ValueError(f"Duplicate imputation columns: {duplicated}")
    schema = preprocessor.schema
    unknown_columns = sorted(set(incomplete.columns) - set(schema.column_names), key=str)
    if unknown_columns:
        raise ValueError(f"Unknown imputation columns: {unknown_columns}")

    original_index = incomplete.index.copy()
    input_frame = incomplete.reset_index(drop=True).copy()
    row_count = len(input_frame)
    full_frame = pd.DataFrame(
        {name: pd.Series([pd.NA] * row_count) for name in schema.column_names}
    )
    for name in input_frame.columns:
        full_frame[name] = input_frame[name]

    supplied = pd.DataFrame(False, index=full_frame.index, columns=schema.column_names, dtype=bool)
    for name in input_frame.columns:
        supplied[name] = True
    if targets is None:
        target_cells = full_frame.isna()
    else:
        target_cells = _target_cells(schema, full_frame, targets, supplied)
    full_frame = full_frame.mask(target_cells)
    _validate_domain_conditions(preprocessor, full_frame, missing_are_targets=True)
    _validate_observed_constraints(preprocessor, full_frame, target_cells)
    mask = (~target_cells).to_numpy(dtype=np.bool_)
    encoded = preprocessor.transform(full_frame)
    for index, name in enumerate(schema.column_names):
        unknown = mask[:, index] & (encoded.states[:, index] == int(ValueState.UNKNOWN))
        # Open vocabularies may have unseen observations on the test split. Keep
        # their original values and the tokenizer's UNKNOWN state as context.
        if unknown.any() and schema.feature(name).categories:
            bad_values = full_frame.loc[unknown, name].astype(str).unique().tolist()
            raise ValueError(f"Unknown values for observed column {name!r}: {bad_values}")

    encoded.values[~mask] = 0.0
    encoded.states[~mask] = int(ValueState.ARTIFICIAL_MASK)
    return ImputationBatch(
        encoded=encoded,
        mask=mask,
        frame=full_frame,
        index=original_index,
    )


def impute(
    matcher: PredictiveMatcher,
    incomplete: pd.DataFrame,
    *,
    targets: pd.DataFrame | None = None,
    seed: int = 17,
    source_ids=None,
):
    """Complete selected cells. Source IDs refer to original zero-based CSV positions."""
    batch = encode_imputation(matcher.preprocessor, incomplete, targets)
    frame, report = matcher.generate(batch, seed, imputation=True, source_ids=source_ids)
    frame.index = batch.index
    return frame, report


def complete_rows(
    matcher: PredictiveMatcher,
    partial: pd.DataFrame,
    *,
    completions_per_row: int = 1,
    targets: pd.DataFrame | None = None,
    seed: int = 17,
    source_ids=None,
) -> CompletionResult:
    """Repeat each request with independent donor draws from a seeded stream."""
    if completions_per_row <= 0:
        raise ValueError("completions_per_row must be positive")
    if partial.index.has_duplicates:
        raise ValueError("partial dataframe index must be unique for completion tracing")
    preprocessor = matcher.preprocessor
    batch = encode_imputation(preprocessor, partial, targets)
    row_count = len(partial)
    positions = np.repeat(np.arange(row_count), completions_per_row)
    encoded = EncodedTable(
        batch.encoded.values[positions], batch.encoded.states[positions], batch.encoded.columns
    )
    expanded = ImputationBatch(
        encoded,
        batch.mask[positions],
        batch.frame.iloc[positions].reset_index(drop=True),
        batch.index[positions],
    )
    ids = None if source_ids is None else np.repeat(source_ids, completions_per_row)
    completed, report = matcher.generate(expanded, seed, imputation=True, source_ids=ids)
    source_labels = np.repeat(partial.index.to_numpy(), completions_per_row)
    completion_numbers = np.tile(np.arange(completions_per_row), row_count)
    source_name = "source_row"
    completed.index = pd.MultiIndex.from_arrays(
        (source_labels, completion_numbers), names=(source_name, "completion")
    )
    uncertainty = _summarize_completion_uncertainty(
        completed,
        batch.mask,
        preprocessor,
        partial.index,
        completions_per_row,
        source_name,
    )
    return CompletionResult(completed, uncertainty, report)


def _target_cells(
    schema: Any,
    full_frame: pd.DataFrame,
    targets: pd.DataFrame,
    supplied: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize an explicit target mask and check it against the schema."""

    if not isinstance(targets, pd.DataFrame):
        raise TypeError("targets must be a dataframe of booleans")
    if len(targets) != len(full_frame):
        raise ValueError("targets must have one row per input row")
    unknown = sorted(set(targets.columns) - set(schema.column_names), key=str)
    if unknown:
        raise ValueError(f"Unknown target columns: {unknown}")
    resolved = pd.DataFrame(False, index=full_frame.index, columns=schema.column_names, dtype=bool)
    if (
        targets.columns.has_duplicates
        or targets.isna().any().any()
        or not all(pd.api.types.is_bool_dtype(t) for t in targets.dtypes)
    ):
        raise ValueError("targets requires unique columns of non-null booleans")
    for name in targets.columns:
        resolved[name] = targets[name].to_numpy(dtype=bool)
    # A column that was not supplied cannot be context, whatever the mask says.
    resolved |= ~supplied
    for feature in schema.features:
        context_null = ~resolved[feature.name] & full_frame[feature.name].isna()
        if not feature.nullable and bool(context_null.any()):
            rows = full_frame.index[context_null].tolist()
            raise ValueError(
                f"Column {feature.name!r} is not nullable, so a null cell cannot be "
                f"context; mark it as a target or supply a value. Rows: {rows}"
            )
    return resolved


def _condition_frame(
    conditions: Mapping[str, Any] | pd.DataFrame | None,
    rows: int | None,
) -> tuple[pd.DataFrame, int]:
    if rows is not None and rows <= 0:
        raise ValueError("rows must be positive")
    if conditions is None:
        row_count = 100 if rows is None else rows
        return pd.DataFrame(index=range(row_count)), row_count
    if isinstance(conditions, Mapping):
        row_count = 100 if rows is None else rows
        return pd.DataFrame([dict(conditions)] * row_count), row_count
    if not isinstance(conditions, pd.DataFrame):
        raise TypeError("conditions must be a mapping, dataframe, or None")
    if conditions.empty:
        raise ValueError("conditions dataframe must contain at least one row and one column")
    if rows is not None and rows != len(conditions):
        raise ValueError("rows must equal the number of rows in the conditions dataframe")
    return conditions.reset_index(drop=True).copy(), len(conditions)


def _validate_domain_conditions(
    preprocessor: TabularPreprocessor,
    condition_frame: pd.DataFrame,
    *,
    missing_are_targets: bool = False,
) -> None:
    for name in condition_frame.columns:
        feature = preprocessor.schema.feature(name)
        series = condition_frame[name]
        missing = series.isna()
        if bool(missing.any()) and not feature.nullable and not missing_are_targets:
            raise ValueError(f"Condition column {name!r} is not nullable")
        if not feature.is_numeric:
            continue
        numeric = numeric_values(series, feature)
        invalid = ~missing & (numeric.isna() | ~np.isfinite(numeric))
        if bool(invalid.any()):
            if feature.is_date:
                raise ValueError(
                    f"Condition column {name!r} requires dates in {feature.date_format}"
                )
            raise ValueError(f"Condition column {name!r} contains non-numeric values")
        observed = numeric[~missing].astype(float)
        if feature.lower is not None and bool((observed < feature.lower).any()):
            lower = (
                date_strings([feature.lower], feature.date_format).iloc[0]
                if feature.is_date
                else feature.lower
            )
            raise ValueError(f"Condition column {name!r} contains values below {lower}")
        if feature.upper is not None and bool((observed > feature.upper).any()):
            upper = (
                date_strings([feature.upper], feature.date_format).iloc[0]
                if feature.is_date
                else feature.upper
            )
            raise ValueError(f"Condition column {name!r} contains values above {upper}")
        if feature.is_date:
            condition_frame[name] = date_strings(numeric, feature.date_format)
        decimal_places = feature.effective_decimal_places
        if decimal_places is not None:
            rounded = observed.round(decimal_places)
            if not np.allclose(observed.to_numpy(), rounded.to_numpy(), rtol=0, atol=1e-9):
                raise ValueError(
                    f"Condition column {name!r} requires at most {decimal_places} decimal places"
                )


def _validate_condition_constraints(
    preprocessor: TabularPreprocessor, condition_frame: pd.DataFrame
) -> None:
    full = condition_frame.reindex(columns=preprocessor.schema.column_names)
    targets = pd.DataFrame(True, index=full.index, columns=full.columns)
    targets[condition_frame.columns] = False
    _validate_observed_constraints(preprocessor, full, targets)


def _validate_observed_constraints(preprocessor, frame, targets=None):
    """Check a rule only where the user supplied every operand it needs."""
    schema = preprocessor.schema
    if targets is None:
        targets = frame.isna()
    for constraint in schema.constraints:
        if constraint.severity != "hard":
            continue
        p = constraint.parameters
        if constraint.kind in {"derived_mapping", "conditional_missing"}:
            missing = constraint.kind == "conditional_missing"
            source = p["if"]["column"] if missing else p["source"]
            target = p["target"]
            check = conditional_missing_violation if missing else derived_mapping_mismatch
            mismatch = ~(targets[source] | targets[target]) & check(p, frame[source], frame[target])
        elif constraint.kind == "ordering":
            mismatch = ordering_violation(p["columns"], frame, schema)
        elif constraint.kind == "year_sum_limit":
            mismatch = ConstraintEngine(schema).violation_masks(frame)[constraint.name]
        else:
            continue
        if bool(mismatch.any()):
            rows = frame.index[mismatch].tolist()
            raise ValueError(
                f"Observed values violate constraint {constraint.name!r} at rows {rows}"
            )


def _summarize_completion_uncertainty(
    samples: pd.DataFrame,
    observed_mask: np.ndarray,
    preprocessor: TabularPreprocessor,
    source_index: pd.Index,
    completions_per_row: int,
    source_name: str,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for row, source_label in enumerate(source_index):
        row_samples = samples.iloc[row * completions_per_row : (row + 1) * completions_per_row]
        for column, feature in enumerate(preprocessor.schema.features):
            if observed_mask[row, column]:
                continue
            values = row_samples[feature.name]
            observed = values.dropna()
            record: dict[str, Any] = {
                source_name: source_label,
                "column": feature.name,
                "kind": feature.kind.value,
                "samples": completions_per_row,
                "missing_rate": float(values.isna().mean()),
                "distinct_values": int(observed.nunique()),
                "mean": np.nan,
                "std": np.nan,
                "minimum": np.nan,
                "maximum": np.nan,
                "mode": pd.NA,
                "mode_probability": np.nan,
            }
            if feature.is_numeric and not observed.empty:
                numeric = numeric_values(observed, feature).astype(float)
                if feature.is_date:
                    record["value_unit"] = "days_since_1970-01-01"
                record.update(
                    {
                        "p05": float(numeric.quantile(0.05)),
                        "p95": float(numeric.quantile(0.95)),
                        "mean": float(numeric.mean()),
                        "std": float(numeric.std(ddof=0)),
                        "minimum": float(numeric.min()),
                        "maximum": float(numeric.max()),
                    }
                )
            elif not observed.empty:
                counts = observed.astype(str).value_counts()
                record["probabilities"] = json.dumps(
                    (counts / len(observed)).to_dict(), sort_keys=True
                )
                record["mode"] = counts.index[0]
                record["mode_probability"] = float(counts.iloc[0] / len(observed))
            records.append(record)
    return pd.DataFrame.from_records(records)
