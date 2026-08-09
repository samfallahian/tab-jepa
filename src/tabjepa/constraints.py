"""Domain and logical constraints applied after inverse transformation."""

from __future__ import annotations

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

    def validate_and_repair(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, ConstraintReport]:
        repaired = frame.copy()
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
            repaired[feature.name] = values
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
                    repaired.loc[expected.notna(), target] = expected[expected.notna()]
            elif constraint.kind == "conditional_missing":
                condition = constraint.parameters["if"]
                source = str(condition["column"])
                target = str(constraint.parameters["target"])
                applies = repaired[source].eq(condition["equals"])
                violation = applies & repaired[target].notna()
                violations[constraint.name] = int(violation.sum())
                if constraint.enforcement == "repair":
                    repaired.loc[applies, target] = pd.NA

        return repaired, ConstraintReport(len(repaired), violations)
