"""Typed dataset schema used by preprocessing, models, and constraints."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum, IntEnum
from typing import Any


class FeatureKind(str, Enum):
    CONTINUOUS = "continuous"
    COUNT = "count"
    ORDINAL = "ordinal"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    IDENTIFIER = "identifier"
    DATE = "date"


class FeatureRole(str, Enum):
    FEATURE = "feature"
    TARGET = "target"
    DERIVED = "derived"


class ValueState(IntEnum):
    OBSERVED = 0
    NATURAL_MISSING = 1
    ARTIFICIAL_MASK = 2
    UNKNOWN = 3
    NOT_APPLICABLE = 4


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: FeatureKind
    role: FeatureRole = FeatureRole.FEATURE
    nullable: bool = False
    missing_semantics: str = "unknown"
    transform: str = "quantile"
    lower: float | None = None
    upper: float | None = None
    decimal_places: int | None = None
    categories: tuple[str, ...] = ()
    decoder: str | None = None
    relationship_groups: tuple[str, ...] = ()
    generative: bool = True
    derived_from: str | None = None
    high_cardinality_threshold: int = 20_000
    missing_values: tuple[str, ...] = ()
    date_format: str = "%Y-%m-%d"

    @property
    def is_date(self) -> bool:
        return self.kind is FeatureKind.DATE

    @property
    def is_numeric(self) -> bool:
        """Whether the model uses a numeric value and likelihood for this feature."""
        return self.kind in {FeatureKind.CONTINUOUS, FeatureKind.COUNT, FeatureKind.DATE}

    @property
    def is_discrete(self) -> bool:
        return self.kind in {
            FeatureKind.ORDINAL,
            FeatureKind.CATEGORICAL,
            FeatureKind.BOOLEAN,
        }

    @property
    def effective_decimal_places(self) -> int | None:
        """Return output precision, including whole-day resolution for dates."""

        return 0 if self.kind in {FeatureKind.COUNT, FeatureKind.DATE} else self.decimal_places

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["kind"] = self.kind.value
        payload["role"] = self.role.value
        payload["categories"] = list(self.categories)
        payload["relationship_groups"] = list(self.relationship_groups)
        payload["missing_values"] = list(self.missing_values)
        if not self.is_date:
            payload.pop("date_format")
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FeatureSpec:
        data = dict(payload)
        data["kind"] = FeatureKind(data["kind"])
        data["role"] = FeatureRole(data.get("role", "feature"))
        data["categories"] = tuple(data.get("categories", ()))
        data["relationship_groups"] = tuple(data.get("relationship_groups", ()))
        data["missing_values"] = tuple(data.get("missing_values", ()))
        return cls(**data)


@dataclass(frozen=True)
class ConstraintSpec:
    name: str
    kind: str
    parameters: dict[str, Any]
    severity: str = "hard"
    enforcement: str = "repair"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ConstraintSpec:
        return cls(
            name=str(payload["name"]),
            kind=str(payload["kind"]),
            parameters=dict(payload.get("parameters", {})),
            severity=str(payload.get("severity", "hard")),
            enforcement=str(payload.get("enforcement", "repair")),
        )


@dataclass(frozen=True)
class DatasetSchema:
    name: str
    features: tuple[FeatureSpec, ...]
    constraints: tuple[ConstraintSpec, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def constraint_names(self) -> tuple[str, ...]:
        return tuple(constraint.name for constraint in self.constraints)

    @property
    def column_names(self) -> list[str]:
        return [feature.name for feature in self.features]

    def feature(self, name: str) -> FeatureSpec:
        for feature in self.features:
            if feature.name == name:
                return feature
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "features": [feature.to_dict() for feature in self.features],
            "constraints": [constraint.to_dict() for constraint in self.constraints],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DatasetSchema:
        return cls(
            name=payload["name"],
            features=tuple(FeatureSpec.from_dict(item) for item in payload["features"]),
            constraints=tuple(
                ConstraintSpec.from_dict(item) for item in payload.get("constraints", ())
            ),
            metadata=dict(payload.get("metadata", {})),
        )
