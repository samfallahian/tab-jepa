"""Domain and logical constraints applied after inverse transformation."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from tabjepa.data.adult import EDUCATION_TO_NUM
from tabjepa.schema import DatasetSchema, FeatureKind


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
            if feature.lower is not None:
                violation |= values < feature.lower
                values = values.clip(lower=feature.lower)
            if feature.upper is not None:
                violation |= values > feature.upper
                values = values.clip(upper=feature.upper)
            if feature.kind is FeatureKind.COUNT:
                values = values.round().astype("Int64")
            repaired[feature.name] = values
            violations[f"{feature.name}_bounds"] = int(violation.sum())

        if self.schema.name == "adult":
            expected = repaired["education"].map(EDUCATION_TO_NUM).astype("Int64")
            current = pd.to_numeric(repaired["education-num"], errors="coerce").astype("Int64")
            mismatch = expected.notna() & (expected != current)
            violations["education_matches_education_num"] = int(mismatch.sum())
            repaired.loc[expected.notna(), "education-num"] = expected[expected.notna()]

            never_worked = repaired["workclass"].eq("Never-worked")
            invalid_occupation = never_worked & repaired["occupation"].notna()
            violations["never_worked_has_no_occupation"] = int(invalid_occupation.sum())
            repaired.loc[never_worked, "occupation"] = pd.NA

        return repaired, ConstraintReport(len(repaired), violations)
