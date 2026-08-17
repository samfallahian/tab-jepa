"""Reversible schema-driven preprocessing for heterogeneous tables."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from tabjepa.schema import DatasetSchema, FeatureSpec, ValueState


@dataclass
class EncodedTable:
    values: np.ndarray
    states: np.ndarray
    columns: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.values.shape != self.states.shape:
            raise ValueError("Encoded values and states must have equal shape")
        if self.values.ndim != 2 or self.values.shape[1] != len(self.columns):
            raise ValueError("Encoded table shape does not match its columns")

    def subset(self, indices: np.ndarray) -> EncodedTable:
        return EncodedTable(self.values[indices], self.states[indices], self.columns)


@dataclass
class _NumericState:
    x_knots: np.ndarray
    q_knots: np.ndarray
    transform: str


@dataclass
class _DiscreteState:
    categories: tuple[str, ...]
    category_to_id: dict[str, int]
    decoder_strategy: str


class TabularPreprocessor:
    """Fit on training data, then reversibly transform mixed-type tables."""

    MISSING_ID = 0
    UNKNOWN_ID = 1
    CATEGORY_OFFSET = 2

    def __init__(self, schema: DatasetSchema, quantile_knots: int = 257):
        self.schema = schema
        self.quantile_knots = quantile_knots
        self._states: dict[str, _NumericState | _DiscreteState] = {}
        self._fitted = False

    def fit(self, frame: pd.DataFrame) -> TabularPreprocessor:
        self._validate_columns(frame)
        states: dict[str, _NumericState | _DiscreteState] = {}
        for feature in self.schema.features:
            series = frame[feature.name]
            if feature.is_numeric:
                states[feature.name] = self._fit_numeric(series, feature)
            elif feature.is_discrete:
                states[feature.name] = self._fit_discrete(series, feature)
            else:
                raise NotImplementedError(f"Unsupported feature kind: {feature.kind.value}")
        self._states = states
        self._fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> EncodedTable:
        self._require_fitted()
        self._validate_columns(frame)
        row_count = len(frame)
        column_count = len(self.schema.features)
        values = np.zeros((row_count, column_count), dtype=np.float32)
        states = np.full(
            (row_count, column_count),
            int(ValueState.OBSERVED),
            dtype=np.int64,
        )
        for index, feature in enumerate(self.schema.features):
            series = frame[feature.name]
            missing = series.isna().to_numpy()
            states[missing, index] = int(ValueState.NATURAL_MISSING)
            fitted = self._states[feature.name]
            if isinstance(fitted, _NumericState):
                values[:, index] = self._transform_numeric(series, fitted)
            else:
                encoded, unknown = self._transform_discrete(series, fitted)
                values[:, index] = encoded
                states[unknown & ~missing, index] = int(ValueState.UNKNOWN)
        return EncodedTable(values, states, tuple(self.schema.column_names))

    def inverse_transform(self, encoded: EncodedTable) -> pd.DataFrame:
        self._require_fitted()
        if tuple(self.schema.column_names) != encoded.columns:
            raise ValueError("Encoded columns do not match preprocessor schema")
        data: dict[str, Any] = {}
        for index, feature in enumerate(self.schema.features):
            values = encoded.values[:, index]
            states = encoded.states[:, index]
            fitted = self._states[feature.name]
            if isinstance(fitted, _NumericState):
                output = self._inverse_numeric(values, fitted, feature)
                missing = states != int(ValueState.OBSERVED)
                output[missing] = np.nan
                if feature.effective_decimal_places == 0:
                    data[feature.name] = pd.array(output, dtype="Float64").astype("Int64")
                else:
                    data[feature.name] = pd.array(output, dtype="Float64")
            else:
                output = self._inverse_discrete(values, fitted)
                missing = states != int(ValueState.OBSERVED)
                output[missing] = pd.NA
                data[feature.name] = output
        return pd.DataFrame(data, columns=self.schema.column_names)

    def cardinality(self, feature_name: str) -> int:
        fitted = self._states[feature_name]
        if not isinstance(fitted, _DiscreteState):
            raise TypeError(f"{feature_name} is not discrete")
        return len(fitted.categories) + self.CATEGORY_OFFSET

    def categories(self, feature_name: str) -> tuple[str, ...]:
        fitted = self._states[feature_name]
        if not isinstance(fitted, _DiscreteState):
            raise TypeError(f"{feature_name} is not discrete")
        return fitted.categories

    def encoded_quantile_knots(self, feature_name: str) -> np.ndarray:
        """The fitted quantile grid of a numeric column, on the encoded scale.

        These knots are the natural quantization of the encoded axis: consecutive
        knots are one quantile step apart, so the gap between them is *wide*
        exactly where the raw column has tied values. The decoder's numeric head
        uses that gap as a bin width, which is what lets a continuous mixture
        represent a point mass.
        """

        fitted = self._states[feature_name]
        if not isinstance(fitted, _NumericState):
            raise TypeError(f"{feature_name} is not numeric")
        return fitted.q_knots.copy()

    def encoded_numeric_value(self, feature_name: str, value: float) -> float:
        fitted = self._states[feature_name]
        if not isinstance(fitted, _NumericState):
            raise TypeError(f"{feature_name} is not numeric")
        base = self._base_forward(np.asarray([value], dtype=np.float64), fitted.transform)
        return float(np.interp(base, fitted.x_knots, fitted.q_knots)[0])

    def to_state_dict(self) -> dict[str, Any]:
        self._require_fitted()
        encoded_states: dict[str, Any] = {}
        for name, state in self._states.items():
            if isinstance(state, _NumericState):
                encoded_states[name] = {
                    "type": "numeric",
                    "x_knots": state.x_knots.tolist(),
                    "q_knots": state.q_knots.tolist(),
                    "transform": state.transform,
                }
            else:
                encoded_states[name] = {
                    "type": "discrete",
                    "categories": list(state.categories),
                    "decoder_strategy": state.decoder_strategy,
                }
        return {
            "schema": self.schema.to_dict(),
            "quantile_knots": self.quantile_knots,
            "states": encoded_states,
        }

    @classmethod
    def from_state_dict(cls, payload: dict[str, Any]) -> TabularPreprocessor:
        schema = DatasetSchema.from_dict(payload["schema"])
        instance = cls(schema, quantile_knots=int(payload["quantile_knots"]))
        states: dict[str, _NumericState | _DiscreteState] = {}
        for name, state in payload["states"].items():
            if state["type"] == "numeric":
                states[name] = _NumericState(
                    x_knots=np.asarray(state["x_knots"], dtype=np.float64),
                    q_knots=np.asarray(state["q_knots"], dtype=np.float64),
                    transform=state["transform"],
                )
            else:
                categories = tuple(state["categories"])
                states[name] = _DiscreteState(
                    categories=categories,
                    category_to_id={
                        category: index + cls.CATEGORY_OFFSET
                        for index, category in enumerate(categories)
                    },
                    decoder_strategy=state.get("decoder_strategy", "exact"),
                )
        instance._states = states
        instance._fitted = True
        return instance

    def _fit_numeric(self, series: pd.Series, feature: FeatureSpec) -> _NumericState:
        observed = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
        if observed.size == 0:
            raise ValueError(f"Numeric feature {feature.name!r} has no observed training values")
        transformed = self._base_forward(observed, feature.transform)
        probability_knots = np.linspace(0.0, 1.0, min(self.quantile_knots, observed.size))
        x_knots = np.quantile(transformed, probability_knots)
        x_knots, unique_indices = np.unique(x_knots, return_index=True)
        q_knots = probability_knots[unique_indices] * 2.0 - 1.0
        if x_knots.size == 1:
            x_knots = np.asarray([x_knots[0] - 1e-6, x_knots[0] + 1e-6])
            q_knots = np.asarray([-1.0, 1.0])
        return _NumericState(x_knots=x_knots, q_knots=q_knots, transform=feature.transform)

    def _fit_discrete(self, series: pd.Series, feature: FeatureSpec) -> _DiscreteState:
        if feature.categories:
            categories = tuple(str(item) for item in feature.categories)
        else:
            observed = series.dropna().astype(str)
            counts = observed.value_counts()
            categories = tuple(sorted(counts.index, key=lambda item: (-int(counts[item]), item)))
        if len(set(categories)) != len(categories):
            raise ValueError(f"Feature {feature.name!r} declares duplicate categories")
        decoder_strategy = (
            "adaptive" if len(categories) > feature.high_cardinality_threshold else "exact"
        )
        return _DiscreteState(
            categories=categories,
            category_to_id={
                category: index + self.CATEGORY_OFFSET for index, category in enumerate(categories)
            },
            decoder_strategy=decoder_strategy,
        )

    def _transform_numeric(self, series: pd.Series, state: _NumericState) -> np.ndarray:
        # ``to_numpy`` may expose the dataframe column's backing memory. The
        # missing-value placeholder below must never mutate the caller's frame.
        raw = pd.to_numeric(series, errors="coerce").to_numpy(
            dtype=np.float64, copy=True
        )
        missing = np.isnan(raw)
        raw[missing] = 0.0
        base = self._base_forward(raw, state.transform)
        transformed = np.interp(base, state.x_knots, state.q_knots)
        transformed[missing] = 0.0
        return transformed.astype(np.float32)

    def _inverse_numeric(
        self,
        values: np.ndarray,
        state: _NumericState,
        feature: FeatureSpec,
    ) -> np.ndarray:
        clipped = np.clip(values.astype(np.float64), -1.0, 1.0)
        base = np.interp(clipped, state.q_knots, state.x_knots)
        result = self._base_inverse(base, state.transform)
        decimal_places = feature.effective_decimal_places
        if decimal_places is not None:
            result = np.round(result, decimals=decimal_places)
        if feature.lower is not None:
            result = np.maximum(result, feature.lower)
        if feature.upper is not None:
            result = np.minimum(result, feature.upper)
        return result

    def _transform_discrete(
        self,
        series: pd.Series,
        state: _DiscreteState,
    ) -> tuple[np.ndarray, np.ndarray]:
        missing = series.isna().to_numpy()
        text = series.astype("string")
        encoded = np.full(len(series), self.UNKNOWN_ID, dtype=np.float32)
        for row, value in enumerate(text):
            if missing[row]:
                encoded[row] = self.MISSING_ID
            else:
                encoded[row] = state.category_to_id.get(str(value), self.UNKNOWN_ID)
        unknown = encoded == self.UNKNOWN_ID
        return encoded, unknown

    def _inverse_discrete(self, values: np.ndarray, state: _DiscreteState) -> np.ndarray:
        rounded = np.rint(values).astype(np.int64)
        output = np.empty(len(rounded), dtype=object)
        for row, index in enumerate(rounded):
            category_index = index - self.CATEGORY_OFFSET
            if 0 <= category_index < len(state.categories):
                output[row] = state.categories[category_index]
            else:
                output[row] = pd.NA
        return output

    @staticmethod
    def _base_forward(values: np.ndarray, transform: str) -> np.ndarray:
        if transform.startswith("log1p"):
            return np.sign(values) * np.log1p(np.abs(values))
        return values

    @staticmethod
    def _base_inverse(values: np.ndarray, transform: str) -> np.ndarray:
        if transform.startswith("log1p"):
            return np.sign(values) * np.expm1(np.abs(values))
        return values

    def _validate_columns(self, frame: pd.DataFrame) -> None:
        missing = [name for name in self.schema.column_names if name not in frame.columns]
        if missing:
            raise ValueError(f"Dataframe is missing schema columns: {missing}")

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("TabularPreprocessor must be fitted before use")
