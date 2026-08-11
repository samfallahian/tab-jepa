"""Domain and logical constraints applied after inverse transformation."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import pandas as pd

from tabjepa.schema import DatasetSchema


@dataclass(frozen=True)
class ConstraintReport:
    rows: int
    violations_before_repair: dict[str, int]


class ConstraintEngine:
    """Apply schema bounds and dataset-specific deterministic relationships."""

    def __init__(self, schema: DatasetSchema):
        self.schema = schema

    def validate_and_repair(
        self,
        frame: pd.DataFrame,
        immutable_columns: Collection[str] = (),
        immutable_cells: pd.DataFrame | None = None,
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
            if (
                list(immutable_cells.columns) != self.schema.column_names
                or len(immutable_cells) != len(repaired)
            ):
                raise ValueError("immutable_cells must match the frame rows and schema columns")
            supplied_mask = immutable_cells.reset_index(drop=True).astype(bool)
            supplied_mask.index = repaired.index
            cell_mask |= supplied_mask
        violations: dict[str, int] = {}
        for feature in self.schema.features:
            if not feature.is_numeric:
                continue
            values = pd.to_numeric(repaired[feature.name], errors="coerce")
            violation = pd.Series(False, index=repaired.index)
            decimal_places = feature.effective_decimal_places
            if decimal_places is not None:
                values = values.round(decimal_places)
            if feature.lower is not None:
                violation |= values < feature.lower
                values = values.clip(lower=feature.lower)
            if feature.upper is not None:
                violation |= values > feature.upper
                values = values.clip(upper=feature.upper)
            if decimal_places == 0:
                values = values.astype("Int64")
            repaired[feature.name] = repaired[feature.name].where(
                cell_mask[feature.name], values
            )
            violations[f"{feature.name}_bounds"] = int(violation.sum())

        for constraint in self.schema.constraints:
            if constraint.kind == "derived_mapping":
                source = str(constraint.parameters["source"])
                target = str(constraint.parameters["target"])
                mapping = constraint.parameters["mapping"]
                expected = repaired[source].map(mapping)
                current = repaired[target]
                mismatch = expected.notna() & (expected.astype(str) != current.astype(str))
                violations[constraint.name] = int(mismatch.sum())
                if constraint.enforcement == "repair":
                    repairable = expected.notna() & ~cell_mask[target]
                    repaired.loc[repairable, target] = expected[repairable]
            elif constraint.kind == "conditional_missing":
                condition = constraint.parameters["if"]
                source = str(condition["column"])
                target = str(constraint.parameters["target"])
                applies = repaired[source].eq(condition["equals"])
                violation = applies & repaired[target].notna()
                violations[constraint.name] = int(violation.sum())
                if constraint.enforcement == "repair":
                    repaired.loc[applies & ~cell_mask[target], target] = pd.NA

        return repaired, ConstraintReport(len(repaired), violations)
