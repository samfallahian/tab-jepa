"""Domain and logical constraints applied after inverse transformation."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tabjepa.canonical import canonical_key, values_equal
from tabjepa.data.dates import numeric_values
from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.schema import DatasetSchema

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

    With exclusive enabled, a known non-trigger also requires a present target.
    """

    condition = parameters["if"]
    assert isinstance(condition, Mapping)
    triggered = source.eq(condition["equals"]).fillna(False).astype(bool)
    violation = triggered & target.notna()
    if bool(parameters.get("exclusive", False)):
        violation = violation | (source.notna() & ~triggered & target.isna())
    return violation


def mapped_values(source: pd.Series, mapping: Mapping) -> pd.Series:
    """Keep exact labels and allow numeric CSV keys to match textual YAML keys."""
    expected = source.map(mapping)
    unresolved = source.notna() & expected.isna()
    if unresolved.any():
        lookup = {canonical_key(k): v for k, v in mapping.items()}
        fallback = source[unresolved].map(canonical_key).map(lookup)
        if fallback.notna().any():
            expected = expected.where(~unresolved, fallback)
    return expected


def derived_mapping_mismatch(
    parameters: Mapping[str, object], source: pd.Series, target: pd.Series
) -> pd.Series:
    """Rows that break a ``derived_mapping``: forward, and in reverse when exclusive.

    Exclusive mappings reserve the mapped target values for the corresponding keys.
    """

    mapping = parameters["mapping"]
    assert isinstance(mapping, Mapping)
    expected = mapped_values(source, mapping)
    mismatch = expected.notna()
    mismatch.loc[mismatch] = ~values_equal(expected[mismatch], target[mismatch])
    if not bool(parameters.get("exclusive", False)):
        return mismatch
    inverse: dict[str, set[str]] = {}
    for key, value in mapping.items():
        inverse.setdefault(canonical_key(value), set()).add(canonical_key(key))
    observed = source.notna() & target.notna()
    if not bool(observed.any()):
        return mismatch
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

    @property
    def is_valid(self) -> bool:
        return not any(self.unresolved_hard_violations.values())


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
    ) -> tuple[pd.DataFrame, ConstraintReport]:
        """Repair violations without changing immutable condition columns or cells."""

        repaired = frame.copy()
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
            if list(immutable_cells.columns) != self.schema.column_names or len(
                immutable_cells
            ) != len(repaired):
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

        for feature in self.schema.features:
            if not feature.is_numeric or feature.is_date:
                continue
            repaired[feature.name] = repaired[feature.name].where(
                cell_mask[feature.name], within_domain(repaired[feature.name], feature)
            )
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
                    expected = mapped_values(repaired[source], mapping)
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
                name: max(0, violations.get(name, 0) - after.get(name, 0)) for name in violations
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
                terms = frame[constraint.parameters["columns"]].apply(
                    pd.to_numeric, errors="coerce"
                )
                masks[constraint.name] = terms.sum(axis=1, skipna=False).gt(year).fillna(False)
            elif constraint.kind == "ordering":
                masks[constraint.name] = ordering_violation(
                    constraint.parameters["columns"], frame, self.schema
                )
        return masks

    def hard_violation_rows(self, masks: Mapping[str, pd.Series], rows: int) -> np.ndarray:
        """Reduce per-constraint row masks to one row mask over *hard* constraints."""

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
