"""Domain and logical constraints applied after inverse transformation."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tabjepa.canonical import canonical_key, values_equal
from tabjepa.data.dates import numeric_values
from tabjepa.data.preprocessing import EncodedTable, TabularPreprocessor
from tabjepa.schema import DatasetSchema, ValueState

# Re-exported: these lived here first and ``synthesis`` imports them from this
# module. They moved to ``tabjepa.canonical`` so the preprocessor's vocabulary
# lookup can share them without importing this module, which imports it.
__all__ = [
    "canonical_key",
    "conditional_missing_violation",
    "derived_mapping_mismatch",
    "values_equal",
]


def conditional_missing_violation(
    parameters: Mapping[str, object], source: pd.Series, target: pd.Series
) -> pd.Series:
    """Rows that break a ``conditional_missing``: forward, and in reverse when exclusive.

    Forward: when the source equals the trigger the target must be missing
    (``previous == 0`` -> no ``pdays``). With ``exclusive: true`` the target is missing
    *only* then: a row whose source is known and is not the trigger must carry a target
    value. That is the half of "missing <=> trigger" the forward rule cannot say, and
    the half repair cannot enforce -- repair can blank a cell, it cannot invent the
    value a blank one should have held -- so it stays a hard violation and
    ``synthesis._resample_failing_rows`` rejects and redraws the row.

    Run 20261212-021114 is the case: Bank Marketing has ``pdays`` missing exactly when
    ``previous == 0`` in all 11,162 source rows, and 590 of 20,000 generated rows (2.9%)
    carried ``previous > 0`` beside a missing ``pdays`` while the report read 1.0000
    constraint validity, because the missingness head is drawn independently of the
    count it depends on.

    A missing source carries no claim either way.
    """

    condition = parameters["if"]
    assert isinstance(condition, Mapping)
    triggered = source.eq(condition["equals"]).fillna(False).astype(bool)
    violation = triggered & target.notna()
    if bool(parameters.get("exclusive", False)):
        violation = violation | (source.notna() & ~triggered & target.isna())
    return violation


def derived_mapping_mismatch(
    parameters: Mapping[str, object], source: pd.Series, target: pd.Series
) -> pd.Series:
    """ """

    mapping = parameters["mapping"]
    assert isinstance(mapping, Mapping)
    expected = source.map(mapping)
    mismatch = expected.notna() & ~values_equal(expected, target)
    if not bool(parameters.get("exclusive", False)):
        return mismatch
    inverse: dict[str, set[str]] = {}
    for key, value in mapping.items():
        inverse.setdefault(canonical_key(value), set()).add(canonical_key(key))
    observed = source.notna() & target.notna()
    if not bool(observed.any()):
        return mismatch
    # ``canonical_key`` costs a one-element Series per call, so key the distinct values
    # only; this runs on every rejection attempt over the whole pending batch.
    target_keys = _canonical_keys(target)
    source_keys = _canonical_keys(source)
    reserved = observed & target_keys.isin(set(inverse))
    allowed = pd.Series(
        [
            bool(is_reserved) and source_key in inverse[target_key]
            for is_reserved, source_key, target_key in zip(reserved, source_keys, target_keys)
        ],
        index=target.index,
        dtype=bool,
    )
    return mismatch | (reserved & ~allowed)


def _canonical_keys(series: pd.Series) -> pd.Series:
    present = series.dropna()
    lookup = {value: canonical_key(value) for value in pd.unique(present)}
    return series.map(lambda value: lookup.get(value, "") if pd.notna(value) else "")


def ordering_violation(
    columns: Collection[str], frame: pd.DataFrame, schema: DatasetSchema
) -> pd.Series:
    """Compare successive observed values, including across missing columns or cells."""
    previous = pd.Series(np.nan, index=frame.index)
    violation = pd.Series(False, index=frame.index)
    for name in columns:
        if name in frame:
            current = numeric_values(frame[name], schema.feature(name)).astype(float)
            violation |= current.lt(previous).fillna(False)
            previous = current.fillna(previous)
    return violation


@dataclass(frozen=True)
class ConstraintReport:
    rows: int
    violations_before_repair: dict[str, int]
    violations_after_repair: dict[str, int] = field(default_factory=dict)
    repairs: dict[str, int] = field(default_factory=dict)
    unresolved_hard_violations: dict[str, int] = field(default_factory=dict)
    rejection_attempts: int = 0

    @property
    def is_valid(self) -> bool:
        return not any(self.unresolved_hard_violations.values())


@dataclass(frozen=True)
class EncodedConstraintSupport:
    """Hard restrictions inferred from observed context before decoder sampling."""

    values: np.ndarray
    states: np.ndarray
    mask: np.ndarray
    categorical_allowed: dict[int, np.ndarray]


class ConstraintViolationError(ValueError):
    def __init__(self, report: ConstraintReport):
        self.report = report
        super().__init__(
            f"Unresolved hard constraint violations: {report.unresolved_hard_violations}"
        )


class ConstraintEngine:
    """Apply schema bounds and dataset-specific deterministic relationships."""

    # Bound on constraint re-passes. A source-side repair can invalidate a constraint
    # that was already processed, so the loop runs to a fixed point.
    MAXIMUM_PASSES = 4

    def __init__(
        self,
        schema: DatasetSchema,
        preprocessor: TabularPreprocessor | None = None,
    ):
        self.schema = schema
        # The *effective* vocabulary of a discrete column is the fitted one when a
        # preprocessor is available, and the declared one otherwise. Without this,
        # ``violation_masks`` emitted no support check at all for columns whose
        # vocabulary was learned at fit time, so an out-of-vocabulary value written by
        # the reverse ``derived_mapping`` repair survived ``reject_unresolved=True``
        # and reached the output CSV.
        self.preprocessor = preprocessor

    def vocabulary(self, name: str) -> tuple[str, ...]:
        feature = self.schema.feature(name)
        if not feature.is_discrete:
            return ()
        if self.preprocessor is not None:
            try:
                return tuple(self.preprocessor.categories(name))
            except (KeyError, TypeError):
                return tuple(feature.categories)
        return tuple(feature.categories)

    def validate_and_repair(
        self,
        frame: pd.DataFrame,
        immutable_columns: Collection[str] = (),
        immutable_cells: pd.DataFrame | None = None,
        reject_unresolved: bool = False,
        fallback: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, ConstraintReport]:
        """Repair violations without changing immutable condition columns or cells.

        ``fallback`` holds, row for row, the value the decoder drew for each cell
        whatever its missingness draw said. It is what lets the reverse half of an
        exclusive ``conditional_missing`` be repaired rather than rejected: a target
        blanked beside a non-trigger source takes back the value it was drawn with.
        Without it that half stays a hard violation.
        """

        repaired = frame.copy()
        if fallback is not None and (
            len(fallback) != len(repaired) or list(fallback.columns) != list(repaired.columns)
        ):
            raise ValueError("fallback must match the frame rows and columns")
        immutable = set(immutable_columns)
        unknown = immutable - set(self.schema.column_names)
        if unknown:
            raise ValueError(f"Unknown immutable columns: {sorted(unknown)}")
        cell_mask = pd.DataFrame(
            False, index=repaired.index, columns=self.schema.column_names, dtype=bool
        )
        for name in immutable:
            cell_mask[name] = True
        if immutable_cells is not None:
            if (
                list(immutable_cells.columns) != self.schema.column_names
                or len(immutable_cells) != len(repaired)
            ):
                raise ValueError("immutable_cells must match the frame rows and schema columns")
            supplied_mask = immutable_cells.reset_index(drop=True).astype(bool)
            supplied_mask.index = repaired.index
            cell_mask |= supplied_mask
        before_masks = self.violation_masks(repaired)
        violations = {name: int(mask.sum()) for name, mask in before_masks.items()}
        def within_domain(column: pd.Series, feature) -> pd.Series:
            values = pd.to_numeric(column, errors="coerce")
            decimal_places = feature.effective_decimal_places
            if decimal_places is not None:
                values = values.round(decimal_places)
            if feature.lower is not None:
                values = values.clip(lower=feature.lower)
            if feature.upper is not None:
                values = values.clip(upper=feature.upper)
            if decimal_places == 0:
                values = values.astype("Int64")
            return values

        if fallback is not None:
            fallback = fallback.copy()
            fallback.index = repaired.index
        for feature in self.schema.features:
            if not feature.is_numeric or feature.is_date:
                continue
            repaired[feature.name] = repaired[feature.name].where(
                cell_mask[feature.name], within_domain(repaired[feature.name], feature)
            )
            # A restored value enters the frame after this loop, so it gets the same
            # rounding and clipping here.
            if fallback is not None and bool(fallback[feature.name].notna().any()):
                fallback[feature.name] = within_domain(fallback[feature.name], feature)

        # Repairs run to a fixed point: the reverse ``derived_mapping`` branch edits a
        # *source* column, which can invalidate a constraint the loop already passed.
        for _ in range(self.MAXIMUM_PASSES):
            source_edited = False
            for constraint in self.schema.constraints:
                if constraint.enforcement != "repair":
                    continue
                if constraint.kind == "derived_mapping":
                    source = str(constraint.parameters["source"])
                    target = str(constraint.parameters["target"])
                    mapping = constraint.parameters["mapping"]
                    expected = repaired[source].map(mapping)
                    mismatch = expected.notna() & ~values_equal(expected, repaired[target])
                    repairable = expected.notna() & ~cell_mask[target]
                    repaired.loc[repairable, target] = expected[repairable]
                    # The target is immutable, so the only way to satisfy the rule is to
                    # move the source -- and only when the target determines it uniquely.
                    still_mismatched = mismatch & cell_mask[target] & ~cell_mask[source]
                    inverse: dict[str, list[object]] = {}
                    for source_value, target_value in mapping.items():
                        inverse.setdefault(canonical_key(target_value), []).append(source_value)
                    allowed_sources = self.vocabulary(source)
                    for row in repaired.index[still_mismatched]:
                        candidates = inverse.get(canonical_key(repaired.at[row, target]), [])
                        if len(candidates) != 1:
                            continue
                        candidate = candidates[0]
                        # A mapping *key* is not necessarily a member of the fitted
                        # vocabulary. Writing one that is not produces a value the
                        # model could never generate and that no downstream check used
                        # to catch.
                        if allowed_sources and canonical_key(candidate) not in {
                            canonical_key(value) for value in allowed_sources
                        }:
                            continue
                        repaired.at[row, source] = candidate
                        source_edited = True
                elif constraint.kind == "conditional_missing":
                    condition = constraint.parameters["if"]
                    source = str(condition["column"])
                    target = str(constraint.parameters["target"])
                    applies = repaired[source].eq(condition["equals"])
                    repaired.loc[applies & ~cell_mask[target], target] = pd.NA
                    if fallback is not None and bool(constraint.parameters.get("exclusive", False)):
                        # The source decides the target's missingness in both
                        # directions, as it already does forward. Rejecting these rows
                        # instead would remove only non-trigger rows and so inflate the
                        # trigger's share: on Bank run 20261212-021114 dropping the 590
                        # offending rows moves ``previous == 0`` from 0.800 to 0.825
                        # against a real 0.735.
                        triggered = applies.fillna(False).astype(bool)
                        blank = repaired[source].notna() & ~triggered & repaired[target].isna()
                        restorable = (
                            blank & ~cell_mask[target] & fallback[target].notna().to_numpy()
                        )
                        if bool(restorable.any()):
                            repaired.loc[restorable, target] = fallback[target].to_numpy()[
                                restorable.to_numpy()
                            ]
            if not source_edited:
                break

        after_masks = self.violation_masks(repaired)
        after = {name: int(mask.sum()) for name, mask in after_masks.items()}
        hard_names = self.hard_constraint_names()
        unresolved = {name: count for name, count in after.items() if name in hard_names and count}
        report = ConstraintReport(
            rows=len(repaired),
            violations_before_repair=violations,
            violations_after_repair=after,
            repairs={
                name: max(0, violations.get(name, 0) - after.get(name, 0))
                for name in violations
            },
            unresolved_hard_violations=unresolved,
        )
        if reject_unresolved and not report.is_valid:
            raise ConstraintViolationError(report)
        return repaired, report

    def violation_masks(self, frame: pd.DataFrame) -> dict[str, pd.Series]:
        """Return a row mask for every declared domain or logical constraint."""

        masks: dict[str, pd.Series] = {}
        for feature in self.schema.features:
            values = frame[feature.name]
            if not feature.nullable:
                masks[f"{feature.name}_nonnullable"] = values.isna()
            if feature.is_numeric:
                numeric = numeric_values(values, feature)
                violation = values.notna() & numeric.isna()
                decimal_places = feature.effective_decimal_places
                if decimal_places is not None:
                    violation |= numeric.notna() & ~np.isclose(
                        numeric.astype(float),
                        numeric.astype(float).round(decimal_places),
                        rtol=0.0,
                        atol=1e-9,
                    )
                if feature.lower is not None:
                    violation |= numeric < feature.lower
                if feature.upper is not None:
                    violation |= numeric > feature.upper
                masks[f"{feature.name}_bounds"] = violation.fillna(False)
            else:
                vocabulary = self.vocabulary(feature.name)
                if vocabulary:
                    allowed = {canonical_key(value) for value in vocabulary}
                    masks[f"{feature.name}_support"] = values.notna() & ~values.map(
                        canonical_key
                    ).isin(allowed)

        for constraint in self.schema.constraints:
            if constraint.kind == "derived_mapping":
                source = str(constraint.parameters["source"])
                target = str(constraint.parameters["target"])
                masks[constraint.name] = derived_mapping_mismatch(
                    constraint.parameters, frame[source], frame[target]
                )
            elif constraint.kind == "conditional_missing":
                condition = constraint.parameters["if"]
                target = str(constraint.parameters["target"])
                masks[constraint.name] = conditional_missing_violation(
                    constraint.parameters, frame[str(condition["column"])], frame[target]
                )
            elif constraint.kind == "year_sum_limit":
                date = constraint.parameters["date"]
                days = numeric_values(frame[date], self.schema.feature(date))
                year = pd.to_datetime(days, unit="D", errors="coerce").dt.year
                terms = frame[constraint.parameters["columns"]].apply(pd.to_numeric, errors="coerce")
                masks[constraint.name] = terms.sum(axis=1, skipna=False).gt(year).fillna(False)
            elif constraint.kind == "ordering":
                masks[constraint.name] = ordering_violation(
                    constraint.parameters["columns"], frame, self.schema
                )
        return masks

    def encoded_support(
        self,
        encoded: EncodedTable,
        context_mask: np.ndarray,
        preprocessor: TabularPreprocessor,
        context_values: pd.DataFrame | None = None,
    ) -> EncodedConstraintSupport:
        """Infer deterministic values and categorical supports from observed cells."""

        if context_mask.shape != encoded.values.shape:
            raise ValueError("context_mask must match encoded table shape")
        row_count = encoded.values.shape[0]
        domain = preprocessor.inverse_transform(encoded)
        if context_values is not None:
            for feature in self.schema.features:
                if feature.is_date and feature.name in context_values:
                    domain[feature.name] = context_values[feature.name].array
        known = context_mask.copy()
        forced_mask = np.zeros_like(context_mask, dtype=np.bool_)
        forced_domain = pd.DataFrame(
            {name: pd.Series([pd.NA] * row_count) for name in self.schema.column_names}
        )
        categorical_allowed: dict[int, np.ndarray] = {}

        def force(row: int, column: str, value: object) -> bool:
            index = self.schema.column_names.index(column)
            if known[row, index]:
                current = domain.iat[row, index]
                equal = canonical_key(current) == canonical_key(value)
                if not equal:
                    raise ValueError(
                        f"Observed value for {column!r} conflicts with a hard constraint at row {row}"
                    )
                return False
            domain.iat[row, index] = value
            forced_domain.iat[row, index] = value
            known[row, index] = True
            forced_mask[row, index] = True
            return True

        def restrict_discrete(row: int, column: str, allowed_values: Collection[object]) -> None:
            index = self.schema.column_names.index(column)
            feature = self.schema.features[index]
            if known[row, index] or not feature.is_discrete:
                return
            cardinality = preprocessor.cardinality(column)
            allowed = categorical_allowed.setdefault(
                index, np.ones((row_count, cardinality), dtype=np.bool_)
            )
            row_allowed = np.zeros(cardinality, dtype=np.bool_)
            categories = preprocessor.categories(column)
            allowed_text = {str(value) for value in allowed_values}
            for category_index, category in enumerate(categories):
                if category in allowed_text:
                    row_allowed[category_index + preprocessor.CATEGORY_OFFSET] = True
            allowed[row] &= row_allowed
            if not allowed[row].any():
                raise ValueError(
                    f"Hard constraints leave no valid support for {column!r} at row {row}"
                )

        for _ in range(max(1, len(self.schema.constraints) + 1)):
            changed = False
            for constraint in self.schema.constraints:
                if constraint.severity != "hard":
                    continue
                if constraint.kind == "derived_mapping":
                    source = str(constraint.parameters["source"])
                    target = str(constraint.parameters["target"])
                    mapping = constraint.parameters["mapping"]
                    source_index = self.schema.column_names.index(source)
                    target_index = self.schema.column_names.index(target)
                    for row in range(row_count):
                        if known[row, source_index] and pd.notna(domain.iat[row, source_index]):
                            source_value = domain.iat[row, source_index]
                            expected = mapping.get(source_value, mapping.get(str(source_value)))
                            if expected is not None:
                                changed |= force(row, target, expected)
                        if known[row, target_index] and pd.notna(domain.iat[row, target_index]):
                            target_value = domain.iat[row, target_index]
                            inverse = [
                                key
                                for key, value in mapping.items()
                                if canonical_key(value) == canonical_key(target_value)
                            ]
                            if inverse:
                                restrict_discrete(row, source, inverse)
                elif constraint.kind == "conditional_missing":
                    condition = constraint.parameters["if"]
                    source = str(condition["column"])
                    target = str(constraint.parameters["target"])
                    source_index = self.schema.column_names.index(source)
                    target_index = self.schema.column_names.index(target)
                    exclusive = bool(constraint.parameters.get("exclusive", False))
                    for row in range(row_count):
                        if known[row, source_index] and str(domain.iat[row, source_index]) == str(
                            condition["equals"]
                        ):
                            changed |= force(row, target, pd.NA)
                        # Exclusive: the target is missing only under the trigger, so
                        # a target known to be missing fixes the source. (A known
                        # non-trigger source cannot force the target the other way:
                        # there is no value to force, so the draw is left to the model
                        # and a missing one is rejected.)
                        if (
                            exclusive
                            and known[row, target_index]
                            and pd.isna(domain.iat[row, target_index])
                            and not (
                                known[row, source_index]
                                and pd.isna(domain.iat[row, source_index])
                            )
                        ):
                            changed |= force(row, source, condition["equals"])
                        if (
                            known[row, target_index]
                            and pd.notna(domain.iat[row, target_index])
                            and self.schema.features[source_index].is_discrete
                        ):
                            allowed_values = [
                                value
                                for value in preprocessor.categories(source)
                                if str(value) != str(condition["equals"])
                            ]
                            restrict_discrete(row, source, allowed_values)
            if not changed:
                break

        forced_encoded = preprocessor.transform(forced_domain)
        forced_encoded.values[~forced_mask] = 0.0
        forced_encoded.states[~forced_mask] = int(ValueState.ARTIFICIAL_MASK)
        return EncodedConstraintSupport(
            values=forced_encoded.values,
            states=forced_encoded.states,
            mask=forced_mask,
            categorical_allowed=categorical_allowed,
        )

    def hard_violation_rows(self, masks: Mapping[str, pd.Series], rows: int) -> np.ndarray:
        """Reduce per-constraint row masks to one row mask over *hard* constraints.

        Public because rejection sampling is per row, not per batch: rows are drawn
        independently, so a caller needs to know *which* rows to redraw rather than
        only whether the batch as a whole is clean. Takes the masks from
        :meth:`violation_masks` rather than a frame so a caller that also needs the
        per-constraint counts does not pay for them twice.
        """

        failing = np.zeros(rows, dtype=np.bool_)
        for name in self.hard_constraint_names():
            mask = masks.get(name)
            if mask is not None:
                failing |= mask.to_numpy(dtype=np.bool_, na_value=False)
        return failing

    def hard_constraint_names(self) -> set[str]:
        names: set[str] = set()
        for feature in self.schema.features:
            if not feature.nullable:
                names.add(f"{feature.name}_nonnullable")
            if feature.is_numeric:
                names.add(f"{feature.name}_bounds")
            elif self.vocabulary(feature.name):
                names.add(f"{feature.name}_support")
        names.update(
            constraint.name
            for constraint in self.schema.constraints
            if constraint.severity == "hard"
        )
        return names
