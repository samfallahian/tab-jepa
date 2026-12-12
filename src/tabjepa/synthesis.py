"""High-level unconditional and partial-column conditional synthesis."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

from tabjepa import console
from tabjepa.constraints import (
    ConstraintEngine,
    ConstraintReport,
    ConstraintViolationError,
    EncodedConstraintSupport,
    derived_mapping_mismatch,
    ordering_violation,
)
from tabjepa.data.dates import date_csv_dtypes, date_strings, numeric_values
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


class GenerationProgress:
    """Live progress for one ``synthesize`` / ``impute`` call.

    A draw is ``(1 + refinement_rounds)`` flow integrations of ``flow_steps`` steps
    each, all rows at once, followed by decoding and the constraint pass; rows that
    still violate a hard constraint are redrawn. The bar therefore counts flow
    *steps* (the only part long enough to need a bar), the status shows the pass and
    the post-processing phase, and each draw ends with one line saying how many rows
    were accepted. ``enabled=False`` makes every method a no-op, which is the default
    for library callers so that tests and the training preview stay silent.
    """

    def __init__(
        self,
        enabled: bool,
        *,
        flow_steps: int = 1,
        refinement_rounds: int = 0,
        verb: str = "generating",
    ):
        self.enabled = enabled
        self.flow_steps = max(1, int(flow_steps))
        self.passes = 1 + max(0, int(refinement_rounds))
        self.verb = verb
        self._bar: console.Progress | None = None
        self._started = 0.0

    @classmethod
    def disabled(cls) -> GenerationProgress:
        return cls(False)

    @contextlib.contextmanager
    def attempt(self, attempt: int, rows: int) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        label = (f"{self.verb} {rows:,} rows" if attempt == 0
                 else f"redraw {attempt} {console.glyph('dot')} {rows:,} rows")
        total = self.flow_steps * self.passes
        self._started = time.monotonic()
        with console.Progress(total, label, unit="step", plain_every=10.0) as bar:
            self._bar = bar
            if self.passes > 1:
                bar.update(**{"pass": f"1/{self.passes}"})

            def tick(residual: torch.Tensor) -> None:
                # Without a sync the host races ahead of an asynchronous GPU queue and
                # the bar reaches 100% long before the work does.
                _synchronize(residual.device)
                done = bar.completed + 1
                if self.passes > 1:
                    current = min(self.passes, (done - 1) // self.flow_steps + 1)
                    bar.advance(**{"pass": f"{current}/{self.passes}"})
                else:
                    bar.advance()

            try:
                with console.steps_reporting_to(tick):
                    yield
            finally:
                self._bar = None

    def status(self, text: str) -> None:
        if self._bar is not None:
            self._bar.update(status=text)

    def finished(self, attempt: int, rows: int, accepted: int, remaining: int,
                 last_attempt: bool) -> None:
        if not self.enabled:
            return
        dot = console.glyph("dot")
        elapsed = console.duration(time.monotonic() - self._started)
        what = "drawn" if attempt == 0 else "redrawn"
        message = f"{rows:,} rows {what} in {elapsed} {dot} {accepted:,} accepted"
        if remaining == 0:
            console.success(message)
        elif last_attempt:
            console.warning(f"{message} {dot} {remaining:,} still violate a hard constraint "
                            "and no redraws are left")
        else:
            console.success(f"{message} {dot} {remaining:,} violate a hard constraint, "
                            "redrawing those")


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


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
    normalized = preprocessor.inverse_transform(encoded)[list(condition_frame.columns)]
    for name in set(date_csv_dtypes(schema)) & set(condition_frame.columns):
        normalized[name] = condition_frame[name]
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
    generator: torch.Generator | None = None,
    refinement_rounds: int = 0,
    progress: bool = False,
) -> tuple[pd.DataFrame, ConstraintReport]:
    """Generate complete domain-scale rows, optionally conditioned on some columns.

    ``progress=True`` draws a live progress bar and per-draw summary lines on stdout
    (see :class:`GenerationProgress`); library callers get silence by default.

    ``generator`` makes the output reproducible without ``seed_everything`` mutating
    the process-global RNG, which a library caller cannot be asked to accept.
    """

    if model.schema.column_names != preprocessor.schema.column_names:
        raise ValueError("model and preprocessor schemas do not match")
    if max_rejection_attempts < 0:
        raise ValueError("max_rejection_attempts must be nonnegative")
    tracker = GenerationProgress(progress, flow_steps=flow_steps,
                                 refinement_rounds=refinement_rounds, verb="generating")
    batch = encode_conditions(preprocessor, conditions, rows)
    device = _sampling_device(model, device)
    values = torch.from_numpy(batch.encoded.values).to(device)
    states = torch.from_numpy(batch.encoded.states).to(device)
    condition_mask = torch.from_numpy(batch.mask).to(device)
    engine = ConstraintEngine(preprocessor.schema, preprocessor)
    support = engine.encoded_support(batch.encoded, batch.mask, preprocessor, batch.frame)
    support_tensors = _support_tensors(support, device)
    condition_columns = pd.DataFrame(batch.mask, columns=preprocessor.schema.column_names)
    restorable = _restorable_targets(preprocessor.schema)
    # ``draw`` and ``repair`` are called in turn on the same pending rows; the values
    # the decoder drew for cells it then marked missing travel between them here.
    fallback: dict[str, pd.DataFrame | None] = {"frame": None}

    def draw(pending: np.ndarray) -> pd.DataFrame:
        row_index = torch.from_numpy(pending).to(device)
        sampled_values, sampled_states = model.sample_conditional(
            values[row_index],
            states[row_index],
            condition_mask[row_index],
            flow_steps,
            generator=generator,
            refinement_rounds=refinement_rounds,
            **_slice_support(support_tensors, row_index),
        )
        tracker.status("decoding")
        # Derived columns are rebuilt from their source as part of decoding, not as a
        # repair: the decoder does not model them at all when their source cannot be
        # missing. The relationship therefore holds by construction, and the constraint
        # report counts only violations the model is actually responsible for.
        drawn = _decode_samples(preprocessor, sampled_values, sampled_states)
        fallback["frame"] = _decode_values(preprocessor, sampled_values, restorable)
        for name in set(date_csv_dtypes(preprocessor.schema)) & set(batch.frame.columns):
            drawn[name] = batch.frame[name].iloc[pending].array
        rebuilt, _ = preprocessor.reconstruct_derived(
            drawn, protected=condition_columns.iloc[pending].reset_index(drop=True)
        )
        return rebuilt

    def repair(drawn: pd.DataFrame, pending: np.ndarray) -> pd.DataFrame:
        repaired, _ = engine.validate_and_repair(
            drawn,
            immutable_columns=batch.frame.columns,
            reject_unresolved=False,
            fallback=fallback["frame"],
        )
        return repaired

    frame, report = _resample_failing_rows(
        engine,
        len(batch.mask),
        max_rejection_attempts,
        draw,
        repair,
        progress=tracker,
    )
    # Assignment is deliberately last as a defense against future repair rules that
    # do not yet understand immutable columns.
    for name in batch.frame.columns:
        frame[name] = batch.frame[name].array
    return frame, report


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

    _validate_domain_conditions(preprocessor, full_frame, missing_are_targets=True)
    _validate_observed_constraints(preprocessor, full_frame)
    supplied = pd.DataFrame(
        False, index=full_frame.index, columns=schema.column_names, dtype=bool
    )
    for name in input_frame.columns:
        supplied[name] = True
    if targets is None:
        target_cells = full_frame.isna()
    else:
        target_cells = _target_cells(schema, full_frame, targets, supplied)
    mask = (~target_cells).to_numpy(dtype=np.bool_)
    encoded = preprocessor.transform(full_frame)
    for index, name in enumerate(schema.column_names):
        unknown = mask[:, index] & (
            encoded.states[:, index] == int(ValueState.UNKNOWN)
        )
        if unknown.any():
            bad_values = full_frame.loc[unknown, name].astype(str).unique().tolist()
            raise ValueError(f"Unknown values for observed column {name!r}: {bad_values}")

    normalized = preprocessor.inverse_transform(encoded)
    for name in date_csv_dtypes(schema):
        normalized[name] = full_frame[name]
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
    targets: pd.DataFrame | None = None,
    device: torch.device | None = None,
    max_rejection_attempts: int = 10,
    generator: torch.Generator | None = None,
    refinement_rounds: int = 0,
    progress: bool = False,
) -> tuple[pd.DataFrame, ConstraintReport]:
    """Impute every target cell while preserving observed cells.

    Targets default to the null and omitted cells. Pass ``targets`` to condition on a
    null instead of filling it -- see :func:`encode_imputation`.
    """

    if model.schema.column_names != preprocessor.schema.column_names:
        raise ValueError("model and preprocessor schemas do not match")
    if max_rejection_attempts < 0:
        raise ValueError("max_rejection_attempts must be nonnegative")
    tracker = GenerationProgress(progress, flow_steps=flow_steps,
                                 refinement_rounds=refinement_rounds, verb="imputing")
    batch = encode_imputation(preprocessor, incomplete, targets)
    device = _sampling_device(model, device)
    values = torch.from_numpy(batch.encoded.values).to(device)
    states = torch.from_numpy(batch.encoded.states).to(device)
    condition_mask = torch.from_numpy(batch.mask).to(device)
    engine = ConstraintEngine(preprocessor.schema, preprocessor)
    support = engine.encoded_support(batch.encoded, batch.mask, preprocessor, batch.frame)
    support_tensors = _support_tensors(support, device)
    forced_missing = torch.from_numpy(
        support.mask & (support.states != int(ValueState.OBSERVED))
    ).to(device)
    immutable_cells = pd.DataFrame(batch.mask, columns=preprocessor.schema.column_names)
    nullable = torch.tensor(
        [feature.nullable for feature in preprocessor.schema.features],
        dtype=torch.bool,
        device=device,
    ).unsqueeze(0)
    restorable = _restorable_targets(preprocessor.schema)
    fallback: dict[str, pd.DataFrame | None] = {"frame": None}

    def draw(pending: np.ndarray) -> pd.DataFrame:
        row_index = torch.from_numpy(pending).to(device)
        row_condition = condition_mask[row_index]
        sampled_values, sampled_states = model.sample_conditional(
            values[row_index],
            states[row_index],
            row_condition,
            flow_steps,
            generator=generator,
            refinement_rounds=refinement_rounds,
            **_slice_support(support_tensors, row_index),
        )
        tracker.status("decoding")
        # The decoder always samples a value, even when its missingness head fired
        # ``NATURAL_MISSING``. For a non-nullable column that state is meaningless and
        # the value is what was asked for. For a *nullable* column it is the model's
        # answer, and overwriting it here forced imputation to emit a value drawn from
        # a head that was never conditioned on the cell being present -- so `impute`
        # could essentially never return NULL, and `occupation`'s ``not_collected``
        # semantics was destroyed on every round trip.
        force_observed = ~row_condition & ~forced_missing[row_index] & ~nullable
        sampled_states = sampled_states.masked_fill(force_observed, int(ValueState.OBSERVED))
        # An observed cell is never overwritten by reconstruction: if a user supplies an
        # education-num that disagrees with the education they also supplied, that is a
        # conflict for the constraint pass to resolve, not for reconstruction.
        drawn = _decode_samples(preprocessor, sampled_values, sampled_states)
        fallback["frame"] = _decode_values(preprocessor, sampled_values, restorable)
        for name in date_csv_dtypes(preprocessor.schema):
            drawn[name] = drawn[name].where(
                ~immutable_cells[name].to_numpy()[pending], batch.frame[name].iloc[pending].array
            )
        rebuilt, _ = preprocessor.reconstruct_derived(
            drawn, protected=immutable_cells.iloc[pending].reset_index(drop=True)
        )
        return rebuilt

    def repair(drawn: pd.DataFrame, pending: np.ndarray) -> pd.DataFrame:
        repaired, _ = engine.validate_and_repair(
            drawn,
            immutable_cells=immutable_cells.iloc[pending].reset_index(drop=True),
            reject_unresolved=False,
            fallback=fallback["frame"],
        )
        return repaired

    frame, report = _resample_failing_rows(
        engine,
        len(batch.mask),
        max_rejection_attempts,
        draw,
        repair,
        progress=tracker,
    )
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
    targets: pd.DataFrame | None = None,
    device: torch.device | None = None,
    max_rejection_attempts: int = 10,
    generator: torch.Generator | None = None,
    refinement_rounds: int = 0,
    progress: bool = False,
) -> CompletionResult:
    """Draw one or more joint completions for every partially observed row.

    This is the multi-sample form of :func:`impute`. Target cells are completed
    jointly, and repeated samples expose conditional uncertainty.
    """

    if completions_per_row <= 0:
        raise ValueError("completions_per_row must be positive")
    if partial.index.has_duplicates:
        raise ValueError("partial dataframe index must be unique for completion tracing")
    batch = encode_imputation(preprocessor, partial, targets)
    row_count = len(partial)
    source_positions = np.repeat(np.arange(row_count), completions_per_row)
    expanded = batch.frame.iloc[source_positions].reset_index(drop=True)
    # The expanded frame repeats each row, so the target mask has to repeat with it --
    # otherwise "this null is context" would silently revert to "fill this in".
    expanded_targets = (
        None
        if targets is None
        else pd.DataFrame(~batch.mask, columns=preprocessor.schema.column_names)
        .iloc[source_positions]
        .reset_index(drop=True)
    )
    completed, report = impute(
        model,
        preprocessor,
        expanded,
        flow_steps=flow_steps,
        targets=expanded_targets,
        device=device,
        max_rejection_attempts=max_rejection_attempts,
        generator=generator,
        refinement_rounds=refinement_rounds,
        progress=progress,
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


def _accumulate_violations(
    totals: dict[str, int],
    masks: Mapping[str, pd.Series],
    keep: np.ndarray,
) -> None:
    for name, mask in masks.items():
        selected = mask.to_numpy(dtype=np.bool_, na_value=False) & keep
        totals[name] = totals.get(name, 0) + int(selected.sum())


def _resample_failing_rows(
    engine: ConstraintEngine,
    row_count: int,
    max_rejection_attempts: int,
    draw: Callable[[np.ndarray], pd.DataFrame],
    repair: Callable[[pd.DataFrame, np.ndarray], pd.DataFrame],
    progress: GenerationProgress | None = None,
) -> tuple[pd.DataFrame, ConstraintReport]:
    """Draw rows, keep the ones that satisfy every hard constraint, redraw the rest.

    Rejection used to be all-or-nothing over the batch: one unrepairable row threw
    away every other row and the whole flow integration with it. Because rows are
    generated independently -- ``flow.sample`` starts from independent noise and
    the decoder draws per row -- batch acceptance is ``p ** rows``, so at a very
    good per-row validity of 0.999 a 10,000-row request succeeds about 4.5e-5 of the
    time. The feature was unusable at realistic row counts for reasons that had
    nothing to do with model quality.

    Independence is also what makes per-row acceptance unbiased: conditioning on
    validity factorizes across rows, so keeping a valid row and redrawing its
    neighbour samples from exactly the same distribution as redrawing both.

    ``draw`` receives the positional indices still outstanding and returns their
    freshly sampled rows in domain space; ``repair`` receives those rows plus the
    same indices, so it can restrict itself to the matching immutable cells. The
    reported counts cover the rows that were ultimately accepted, plus the leftovers
    on the failure path -- a discarded draw is not a property of the output.
    """

    hard_names = engine.hard_constraint_names()
    pending = np.arange(row_count)
    accepted_indices: list[np.ndarray] = []
    accepted_frames: list[pd.DataFrame] = []
    before_totals: dict[str, int] = {}
    after_totals: dict[str, int] = {}
    attempts = 0

    def report(unresolved: dict[str, int]) -> ConstraintReport:
        return ConstraintReport(
            rows=row_count,
            violations_before_repair=dict(before_totals),
            violations_after_repair=dict(after_totals),
            repairs={
                name: max(0, count - after_totals.get(name, 0))
                for name, count in before_totals.items()
            },
            unresolved_hard_violations=unresolved,
            rejection_attempts=attempts,
        )

    tracker = progress if progress is not None else GenerationProgress.disabled()
    for attempt in range(max_rejection_attempts + 1):
        attempts = attempt
        with tracker.attempt(attempt, len(pending)):
            drawn = draw(pending)
            tracker.status("checking constraints")
            before_masks = engine.violation_masks(drawn)
            tracker.status("repairing constraints")
            repaired = repair(drawn, pending)
            after_masks = engine.violation_masks(repaired)
            failing = engine.hard_violation_rows(after_masks, len(pending))
        keep = ~failing
        tracker.finished(attempt, len(pending), int(keep.sum()), int(failing.sum()),
                         last_attempt=attempt == max_rejection_attempts)
        if keep.any():
            _accumulate_violations(before_totals, before_masks, keep)
            _accumulate_violations(after_totals, after_masks, keep)
            accepted_indices.append(pending[keep])
            accepted_frames.append(repaired.loc[keep].reset_index(drop=True))
        pending = pending[failing]
        if pending.size == 0:
            break

    if pending.size:
        _accumulate_violations(before_totals, before_masks, failing)
        _accumulate_violations(after_totals, after_masks, failing)
        unresolved: dict[str, int] = {}
        for name in hard_names:
            mask = after_masks.get(name)
            if mask is None:
                continue
            count = int((mask.to_numpy(dtype=np.bool_, na_value=False) & failing).sum())
            if count:
                unresolved[name] = count
        raise ConstraintViolationError(report(unresolved))

    frame = pd.concat(accepted_frames, ignore_index=True)
    frame.index = pd.Index(np.concatenate(accepted_indices))
    frame = frame.sort_index()
    frame.index = pd.RangeIndex(row_count)
    return frame, report({})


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
    resolved = pd.DataFrame(
        False, index=full_frame.index, columns=schema.column_names, dtype=bool
    )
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


def _slice_support(support: dict[str, object], rows: torch.Tensor) -> dict[str, object]:
    """Restrict the encoded constraint support to a subset of rows.

    Every tensor handed to ``sample_conditional`` is indexed by row, so resampling a
    failing subset means re-slicing all of them together.
    """

    sliced: dict[str, object] = {}
    for name in ("support_values", "support_states", "support_mask"):
        tensor = support[name]
        assert isinstance(tensor, torch.Tensor)
        sliced[name] = tensor[rows]
    allowed = support["categorical_allowed"]
    assert isinstance(allowed, dict)
    sliced["categorical_allowed"] = {
        index: tensor[rows] for index, tensor in allowed.items()
    }
    return sliced


def _decode_samples(
    preprocessor: TabularPreprocessor,
    sampled_values: torch.Tensor,
    sampled_states: torch.Tensor,
) -> pd.DataFrame:
    return preprocessor.inverse_transform(
        EncodedTable(
            sampled_values.cpu().numpy().astype(np.float32),
            sampled_states.cpu().numpy().astype(np.int64),
            tuple(preprocessor.schema.column_names),
        )
    )


def _restorable_targets(schema: Any) -> tuple[str, ...]:
    """Targets of exclusive ``conditional_missing`` rules that repair may un-blank."""

    return tuple(sorted({
        str(constraint.parameters["target"])
        for constraint in schema.constraints
        if constraint.kind == "conditional_missing"
        and constraint.enforcement == "repair"
        and bool(constraint.parameters.get("exclusive", False))
    }))


def _decode_values(
    preprocessor: TabularPreprocessor,
    sampled_values: torch.Tensor,
    columns: tuple[str, ...],
) -> pd.DataFrame | None:
    """Decode the drawn values of ``columns`` as if every cell were present.

    The decoder samples a value for every cell and a missingness state beside it;
    ordinary decoding discards the value wherever the state says missing. An exclusive
    ``conditional_missing`` can overrule that state, and then the discarded value is
    the one the cell should show. Every other column is left null: nothing may read it.
    """

    if not columns:
        return None
    names = tuple(preprocessor.schema.column_names)
    states = np.full(tuple(sampled_values.shape), int(ValueState.NATURAL_MISSING), dtype=np.int64)
    for name in columns:
        states[:, names.index(name)] = int(ValueState.OBSERVED)
    return preprocessor.inverse_transform(
        EncodedTable(sampled_values.cpu().numpy().astype(np.float32), states, names)
    )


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
        numeric = numeric_values(series, feature)
        invalid = ~missing & numeric.isna()
        if bool(invalid.any()):
            if feature.is_date:
                raise ValueError(f"Condition column {name!r} requires dates in {feature.date_format}")
            raise ValueError(f"Condition column {name!r} contains non-numeric values")
        observed = numeric[~missing].astype(float)
        if feature.lower is not None and bool((observed < feature.lower).any()):
            lower = date_strings([feature.lower], feature.date_format).iloc[0] if feature.is_date else feature.lower
            raise ValueError(f"Condition column {name!r} contains values below {lower}")
        if feature.upper is not None and bool((observed > feature.upper).any()):
            upper = date_strings([feature.upper], feature.date_format).iloc[0] if feature.is_date else feature.upper
            raise ValueError(f"Condition column {name!r} contains values above {upper}")
        if feature.is_date:
            condition_frame[name] = date_strings(numeric, feature.date_format)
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
            mismatch = derived_mapping_mismatch(
                constraint.parameters, condition_frame[source], condition_frame[target]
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
        elif constraint.kind == "ordering" and constraint.severity == "hard":
            mismatch = ordering_violation(constraint.parameters["columns"], condition_frame, preprocessor.schema)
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
            mismatch = both_observed & derived_mapping_mismatch(
                constraint.parameters, frame[source], frame[target]
            )
        elif constraint.kind == "conditional_missing":
            condition = constraint.parameters["if"]
            source = str(condition["column"])
            target = str(constraint.parameters["target"])
            mismatch = frame[source].eq(condition["equals"]) & frame[target].notna()
        elif constraint.kind == "ordering" and constraint.severity == "hard":
            mismatch = ordering_violation(constraint.parameters["columns"], frame, preprocessor.schema)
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
                numeric = numeric_values(observed, feature).astype(float)
                if feature.is_date:
                    record["value_unit"] = "days_since_1970-01-01"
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
