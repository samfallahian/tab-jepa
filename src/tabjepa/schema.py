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
    nullable: bool = False
    missing_semantics: str = "unknown"
    transform: str = "quantile"
    lower: float | None = None
    upper: float | None = None
    categories: tuple[str, ...] = ()
    decoder: str | None = None
    relationship_groups: tuple[str, ...] = ()
    generative: bool = True
    derived_from: str | None = None
    high_cardinality_threshold: int = 20_000

    @property
    def is_numeric(self) -> bool:
        return self.kind in {FeatureKind.CONTINUOUS, FeatureKind.COUNT}

    @property
    def is_discrete(self) -> bool:
        return self.kind in {
            FeatureKind.ORDINAL,
            FeatureKind.CATEGORICAL,
            FeatureKind.BOOLEAN,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["kind"] = self.kind.value
        payload["categories"] = list(self.categories)
        payload["relationship_groups"] = list(self.relationship_groups)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FeatureSpec:
        data = dict(payload)
        data["kind"] = FeatureKind(data["kind"])
        data["categories"] = tuple(data.get("categories", ()))
        data["relationship_groups"] = tuple(data.get("relationship_groups", ()))
        return cls(**data)


@dataclass(frozen=True)
class DatasetSchema:
    name: str
    features: tuple[FeatureSpec, ...]
    constraint_names: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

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
            "constraint_names": list(self.constraint_names),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DatasetSchema:
        return cls(
            name=payload["name"],
            features=tuple(FeatureSpec.from_dict(item) for item in payload["features"]),
            constraint_names=tuple(payload.get("constraint_names", ())),
            metadata=dict(payload.get("metadata", {})),
        )
