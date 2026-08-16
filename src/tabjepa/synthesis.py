"""High-level unconditional and partial-column conditional synthesis."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
import torch

from tabjepa.constraints import (
    ConstraintEngine,
    ConstraintReport,
    ConstraintViolationError,
    EncodedConstraintSupport,
)
from tabjepa.data.preprocessing import EncodedTable, TabularPreprocessor
from tabjepa.models.model import TabJEPAFlowModel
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
    report: ConstraintReport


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
    unknown_columns = sorted(
        set(condition_frame.columns) - set(schema.column_names), key=str
    )
    if unknown_columns:
        raise ValueError(f"Unknown condition columns: {unknown_columns}")

    full_frame = pd.DataFrame(
        {name: pd.Series([pd.NA] * row_count) for name in schema.column_names}
    )
    for name in condition_frame.columns:
        full_frame[name] = condition_frame[name].reset_index(drop=True)

    _validate_domain_conditions(preprocessor, condition_frame)
    _validate_condition_constraints(preprocessor, condition_frame)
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
    normalized = preprocessor.inverse_transform(encoded)[list(condition_frame.columns)]
    return ConditionBatch(encoded=encoded, mask=mask, frame=normalized)


@torch.no_grad()
def synthesize(
    model: TabJEPAFlowModel,
    preprocessor: TabularPreprocessor,
    *,
    flow_steps: int,
    conditions: Mapping[str, Any] | pd.DataFrame | None = None,
    rows: int | None = None,
    device: torch.device | None = None,
    max_rejection_attempts: int = 10,
) -> tuple[pd.DataFrame, ConstraintReport]:
    """Generate complete domain-scale rows, optionally conditioned on some columns."""

    if model.schema.column_names != preprocessor.schema.column_names:
        raise ValueError("model and preprocessor schemas do not match")
    if max_rejection_attempts < 0:
        raise ValueError("max_rejection_attempts must be nonnegative")
    batch = encode_conditions(preprocessor, conditions, rows)
    device = _sampling_device(model, device)
    values = torch.from_numpy(batch.encoded.values).to(device)
    states = torch.from_numpy(batch.encoded.states).to(device)
    condition_mask = torch.from_numpy(batch.mask).to(device)
    engine = ConstraintEngine(preprocessor.schema)
    support = engine.encoded_support(batch.encoded, batch.mask, preprocessor)
    support_tensors = _support_tensors(support, device)
    for attempt in range(max_rejection_attempts + 1):
        sampled_values, sampled_states = model.sample_conditional(
            values, states, condition_mask, flow_steps, **support_tensors
        )
        sampled = EncodedTable(
            sampled_values.cpu().numpy().astype(np.float32),
            sampled_states.cpu().numpy().astype(np.int64),
            tuple(preprocessor.schema.column_names),
        )
        frame = preprocessor.inverse_transform(sampled)
        try:
            frame, report = engine.validate_and_repair(
                frame,
                immutable_columns=batch.frame.columns,
                reject_unresolved=True,
            )
        except ConstraintViolationError:
            if attempt == max_rejection_attempts:
                raise
            continue
        report = replace(report, rejection_attempts=attempt)
        break
    # Assignment is deliberately last as a defense against future repair rules that
    # do not yet understand immutable columns.
    for name in batch.frame.columns:
        frame[name] = batch.frame[name].array
    return frame, report


def encode_imputation(
    preprocessor: TabularPreprocessor,
    incomplete: pd.DataFrame,
) -> ImputationBatch:
    """Encode observed cells as context and null or omitted cells as model targets."""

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

    _validate_domain_conditions(preprocessor, full_frame, missing_are_targets=True)
    _validate_observed_constraints(preprocessor, full_frame)
    mask = full_frame.notna().to_numpy(dtype=np.bool_)
    encoded = preprocessor.transform(full_frame)
    for index, name in enumerate(schema.column_names):
        unknown = mask[:, index] & (
            encoded.states[:, index] == int(ValueState.UNKNOWN)
        )
        if unknown.any():
            bad_values = full_frame.loc[unknown, name].astype(str).unique().tolist()
            raise ValueError(f"Unknown values for observed column {name!r}: {bad_values}")

    normalized = preprocessor.inverse_transform(encoded)
    encoded.values[~mask] = 0.0
    encoded.states[~mask] = int(ValueState.ARTIFICIAL_MASK)
    return ImputationBatch(
        encoded=encoded,
        mask=mask,
        frame=normalized,
        index=original_index,
    )


@torch.no_grad()
def impute(
    model: TabJEPAFlowModel,
    preprocessor: TabularPreprocessor,
    incomplete: pd.DataFrame,
    *,
    flow_steps: int,
    device: torch.device | None = None,
    max_rejection_attempts: int = 10,
) -> tuple[pd.DataFrame, ConstraintReport]:
    """Impute every null or omitted schema cell while preserving observed cells."""

    if model.schema.column_names != preprocessor.schema.column_names:
        raise ValueError("model and preprocessor schemas do not match")
    if max_rejection_attempts < 0:
        raise ValueError("max_rejection_attempts must be nonnegative")
    batch = encode_imputation(preprocessor, incomplete)
    device = _sampling_device(model, device)
    values = torch.from_numpy(batch.encoded.values).to(device)
    states = torch.from_numpy(batch.encoded.states).to(device)
    condition_mask = torch.from_numpy(batch.mask).to(device)
    engine = ConstraintEngine(preprocessor.schema)
    support = engine.encoded_support(batch.encoded, batch.mask, preprocessor)
    support_tensors = _support_tensors(support, device)
    forced_missing = torch.from_numpy(
        support.mask & (support.states != int(ValueState.OBSERVED))
    ).to(device)
    immutable_cells = pd.DataFrame(batch.mask, columns=preprocessor.schema.column_names)
    for attempt in range(max_rejection_attempts + 1):
        sampled_values, sampled_states = model.sample_conditional(
            values, states, condition_mask, flow_steps, **support_tensors
        )
        # A decoder always samples a value, even when its missingness head also
        # samples natural missingness. Imputation consumes that sampled value unless
        # a hard support rule explicitly requires structural missingness.
        sampled_states = sampled_states.masked_fill(
            ~condition_mask & ~forced_missing, int(ValueState.OBSERVED)
        )
        sampled = EncodedTable(
            sampled_values.cpu().numpy().astype(np.float32),
            sampled_states.cpu().numpy().astype(np.int64),
            tuple(preprocessor.schema.column_names),
        )
        frame = preprocessor.inverse_transform(sampled)
        try:
            frame, report = engine.validate_and_repair(
                frame,
                immutable_cells=immutable_cells,
                reject_unresolved=True,
            )
        except ConstraintViolationError:
            if attempt == max_rejection_attempts:
                raise
            continue
        report = replace(report, rejection_attempts=attempt)
        break
    frame = frame.where(~immutable_cells, batch.frame)
    frame.index = batch.index
    return frame, report


@torch.no_grad()
def complete_rows(
    model: TabJEPAFlowModel,
    preprocessor: TabularPreprocessor,
    partial: pd.DataFrame,
    *,
    flow_steps: int,
    completions_per_row: int = 1,
    device: torch.device | None = None,
    max_rejection_attempts: int = 10,
) -> CompletionResult:
    """Draw one or more joint completions for every partially observed row.

    This is the multi-sample form of :func:`impute`. Null and omitted cells are
    completed jointly, and repeated samples expose conditional uncertainty.
    """

    if completions_per_row <= 0:
        raise ValueError("completions_per_row must be positive")
    if partial.index.has_duplicates:
        raise ValueError("partial dataframe index must be unique for completion tracing")
    batch = encode_imputation(preprocessor, partial)
    row_count = len(partial)
    source_positions = np.repeat(np.arange(row_count), completions_per_row)
    expanded = batch.frame.iloc[source_positions].reset_index(drop=True)
    completed, report = impute(
        model,
        preprocessor,
        expanded,
        flow_steps=flow_steps,
        device=device,
        max_rejection_attempts=max_rejection_attempts,
    )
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


def _support_tensors(
    support: EncodedConstraintSupport, device: torch.device
) -> dict[str, object]:
    return {
        "support_values": torch.from_numpy(support.values).to(device),
        "support_states": torch.from_numpy(support.states).to(device),
        "support_mask": torch.from_numpy(support.mask).to(device),
        "categorical_allowed": {
            index: torch.from_numpy(allowed).to(device)
            for index, allowed in support.categorical_allowed.items()
        },
    }


def _sampling_device(
    model: TabJEPAFlowModel, requested: torch.device | None
) -> torch.device:
    """Return the model device after validating an optional requested device.

    PyTorch can report a parameter on ``mps:0`` (or ``cuda:0``) after the model
    was moved using the unindexed spelling ``mps`` (or ``cuda``). An omitted
    index therefore means the backend's default device and is compatible with
    the concrete index reported by the model.
    """

    model_device = next(model.parameters()).device
    if requested is None:
        return model_device
    requested = torch.device(requested)
    same_backend = requested.type == model_device.type
    compatible_index = (
        requested.index is None
        or model_device.index is None
        or requested.index == model_device.index
    )
    if not (same_backend and compatible_index):
        raise ValueError(
            f"requested device {requested} does not match model device {model_device}"
        )
    return model_device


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
        numeric = pd.to_numeric(series, errors="coerce")
        invalid = ~missing & numeric.isna()
        if bool(invalid.any()):
            raise ValueError(f"Condition column {name!r} contains non-numeric values")
        observed = numeric[~missing].astype(float)
        if feature.lower is not None and bool((observed < feature.lower).any()):
            raise ValueError(f"Condition column {name!r} contains values below {feature.lower}")
        if feature.upper is not None and bool((observed > feature.upper).any()):
            raise ValueError(f"Condition column {name!r} contains values above {feature.upper}")
        decimal_places = feature.effective_decimal_places
        if decimal_places is not None:
            rounded = observed.round(decimal_places)
            if not np.allclose(observed.to_numpy(), rounded.to_numpy(), atol=1e-9):
                raise ValueError(
                    f"Condition column {name!r} requires at most {decimal_places} decimal places"
                )


def _validate_condition_constraints(
    preprocessor: TabularPreprocessor, condition_frame: pd.DataFrame
) -> None:
    supplied = set(condition_frame.columns)
    for constraint in preprocessor.schema.constraints:
        if constraint.kind == "derived_mapping":
            source = str(constraint.parameters["source"])
            target = str(constraint.parameters["target"])
            if source not in supplied or target not in supplied:
                continue
            expected = condition_frame[source].map(constraint.parameters["mapping"])
            mismatch = expected.notna() & (
                condition_frame[target].isna()
                | (expected.astype(str) != condition_frame[target].astype(str))
            )
        elif constraint.kind == "conditional_missing":
            condition = constraint.parameters["if"]
            source = str(condition["column"])
            target = str(constraint.parameters["target"])
            if source not in supplied or target not in supplied:
                continue
            mismatch = condition_frame[source].eq(condition["equals"]) & condition_frame[
                target
            ].notna()
        else:
            continue
        if bool(mismatch.any()):
            rows = condition_frame.index[mismatch].tolist()
            raise ValueError(
                f"Supplied conditions violate constraint {constraint.name!r} at rows {rows}"
            )


def _validate_observed_constraints(
    preprocessor: TabularPreprocessor, frame: pd.DataFrame
) -> None:
    for constraint in preprocessor.schema.constraints:
        if constraint.kind == "derived_mapping":
            source = str(constraint.parameters["source"])
            target = str(constraint.parameters["target"])
            both_observed = frame[source].notna() & frame[target].notna()
            expected = frame[source].map(constraint.parameters["mapping"])
            mismatch = both_observed & (expected.astype(str) != frame[target].astype(str))
        elif constraint.kind == "conditional_missing":
            condition = constraint.parameters["if"]
            source = str(condition["column"])
            target = str(constraint.parameters["target"])
            mismatch = frame[source].eq(condition["equals"]) & frame[target].notna()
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
        row_samples = samples.iloc[
            row * completions_per_row : (row + 1) * completions_per_row
        ]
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
                numeric = pd.to_numeric(observed).astype(float)
                record.update(
                    {
                        "mean": float(numeric.mean()),
                        "std": float(numeric.std(ddof=0)),
                        "minimum": float(numeric.min()),
                        "maximum": float(numeric.max()),
                    }
                )
            elif not observed.empty:
                counts = observed.astype(str).value_counts()
                record["mode"] = counts.index[0]
                record["mode_probability"] = float(counts.iloc[0] / len(observed))
            records.append(record)
    return pd.DataFrame.from_records(records)
