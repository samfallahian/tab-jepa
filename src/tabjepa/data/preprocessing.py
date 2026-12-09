"""Reversible schema-driven preprocessing for heterogeneous tables."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from tabjepa.canonical import canonical_key
from tabjepa.data.dates import date_strings, numeric_values
from tabjepa.schema import DatasetSchema, FeatureRole, FeatureSpec, ValueState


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


def _coerce_like(values: pd.Series, reference: pd.Series) -> pd.Series:
    """Cast ``values`` to the reference column's dtype when that is possible."""

    try:
        return values.astype(reference.dtype)
    except (TypeError, ValueError):
        return values


@dataclass
class _NumericState:
    """Piecewise-linear quantile map between base values and the encoded axis.

    ``q_knots`` is strictly increasing. ``x_knots`` is non-decreasing: a pair of
    equal consecutive base values is an *atom run* -- a tied raw value that owns the
    whole encoded interval between its two knots (see
    ``TabularPreprocessor._atom_run_knots``). The atom arrays are derived from the
    knots, never serialized, so a payload written before atom runs existed (strictly
    increasing ``x_knots``) has none and transforms exactly as before.
    """

    x_knots: np.ndarray
    q_knots: np.ndarray
    transform: str
    empty: bool = False
    atom_values: np.ndarray = field(init=False, repr=False)
    atom_lower: np.ndarray = field(init=False, repr=False)
    atom_upper: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        tied = np.flatnonzero(self.x_knots[1:] == self.x_knots[:-1])
        if self.x_knots.size and np.all(self.x_knots == self.x_knots[0]):
            # A constant column's legacy knots ``[v - 1e-6, v + 1e-6]`` collapse to one
            # float when |v| is large (~1e10). That is the historical degenerate case,
            # not an atom run; keeping it atom-free keeps its encoding bit-identical.
            tied = tied[:0]
        self.atom_values = self.x_knots[tied]
        self.atom_lower = self.q_knots[tied]
        self.atom_upper = self.q_knots[tied + 1]


@dataclass
class _DiscreteState:
    categories: tuple[str, ...]
    category_to_id: dict[str, int]
    decoder_strategy: str
    # Training-split share of each category, parallel to ``categories``. Consumers that
    # need to know which values are rare -- the masking curriculum -- should read this
    # rather than infer it from id order, which only encodes frequency when the
    # vocabulary was learned rather than declared.
    frequencies: tuple[float, ...] = ()
    # Secondary index keyed by ``canonical_key``, so a category survives being
    # respelled by pandas dtype inference. Derived from ``category_to_id``, never
    # serialized: ``from_state_dict`` rebuilds ``category_to_id`` from the stored
    # ``categories``, so every checkpoint -- including ones written before this
    # existed -- gets the index for free with no format bump.
    canonical_to_id: dict[str, int] = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        index: dict[str, int] = {}
        ambiguous: set[str] = set()
        for category, identifier in self.category_to_id.items():
            key = canonical_key(category)
            if index.get(key, identifier) != identifier:
                ambiguous.add(key)
            index[key] = identifier
        # A vocabulary that declares both "1" and "1.0" cannot be disambiguated by
        # canonical key, so those keys are dropped rather than guessed at. The exact
        # lookup still resolves them; only the fallback loses them.
        for key in ambiguous:
            index.pop(key, None)
        self.canonical_to_id = index


@dataclass
class _DerivedState:
    """A deterministic source-to-target lookup for a ``role: derived`` column."""

    source: str
    mapping: dict[str, Any]
    determinism: float


class TabularPreprocessor:
    """Fit on training data, then reversibly transform mixed-type tables."""

    MISSING_ID = 0
    UNKNOWN_ID = 1
    CATEGORY_OFFSET = 2
    # A column declaring ``role: derived`` is a claim that it is a function of another
    # column. Below this agreement rate on the training split the claim is false, and
    # rebuilding the column from its source would destroy information rather than
    # enforce a rule, so the mapping is not registered.
    DERIVED_DETERMINISM = 0.99
    # The finest tail knot spacing, in probability. Below this a decode bin is narrower
    # than the numeric head can represent in float32 (``MixtureLogisticHead.
    # MINIMUM_BIN_WIDTH`` is 1e-6 on the encoded axis, i.e. 5e-7 in probability).
    MINIMUM_TAIL_STEP = 2e-6
    # Width of the interpolation sliver between two *adjacent* atom runs on the
    # encoded axis: wide enough to survive float32 (spacing ~6e-8 near 1), far
    # narrower than any run (at least two grid steps, ~8e-3).
    ATOM_STEP_GAP = 1e-6

    def __init__(
        self,
        schema: DatasetSchema,
        quantile_knots: int = 257,
        tail_knots: bool = True,
        atom_runs: bool = False,
    ):
        self.schema = schema
        self.quantile_knots = quantile_knots
        self.tail_knots = tail_knots
        self.atom_runs = atom_runs
        self._states: dict[str, _NumericState | _DiscreteState] = {}
        self._derived: dict[str, _DerivedState] = {}
        self._rejected_derived: dict[str, float] = {}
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
        self._fit_derived(frame)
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
            if feature.is_date:
                series = self._date_values(series, feature)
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
                if feature.is_date:
                    if fitted.empty:
                        output.fill(np.nan)
                    data[feature.name] = date_strings(output, feature.date_format)
                elif feature.effective_decimal_places == 0:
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

    def category_frequencies(self, feature_name: str) -> tuple[float, ...]:
        """Training-split share of each category, aligned with :meth:`categories`."""

        fitted = self._states[feature_name]
        if not isinstance(fitted, _DiscreteState):
            raise TypeError(f"{feature_name} is not discrete")
        return fitted.frequencies

    def derived_columns(self) -> dict[str, str]:
        """Registered derived columns, mapping each target to the column it follows."""

        return {name: state.source for name, state in self._derived.items()}

    def rejected_derived_columns(self) -> dict[str, float]:
        """Columns that declare ``derived_from`` but are not a function of it.

        Keyed by column, valued by the agreement rate measured on the training split.
        Worth surfacing: it means the metadata and the data disagree.
        """

        return dict(self._rejected_derived)

    def reconstruct_derived(
        self,
        frame: pd.DataFrame,
        protected: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        """Rebuild every derived column from its source, returning per-column changes.

        ``metadata/adult.yaml`` declares ``education-num`` as
        ``role: derived, derived_from: education`` -- a statement that the column is a
        deterministic lookup, not a random variable. The model was spending capacity
        learning that lookup and getting it wrong on roughly half the sampled rows,
        with the constraint repair pass quietly cleaning up afterwards. Reconstructing
        the column from its source makes the relationship exact by construction, and
        it works for any dataset that declares ``derived_from``, including ones with
        no hand-written ``derived_mapping`` constraint.

        ``protected`` marks cells that must not be touched -- a user's conditioning
        value or an observed cell during imputation. A protected target that
        disagrees with its source is left for the constraint pass, which knows how to
        repair the *source* instead.
        """

        self._require_fitted()
        counts: dict[str, int] = {}
        if not self._derived:
            return frame, counts
        result = frame.copy()
        for name, state in self._derived.items():
            if name not in result.columns or state.source not in result.columns:
                continue
            expected = result[state.source].astype("string").map(state.mapping)
            replaceable = expected.notna()
            if protected is not None and name in protected.columns:
                replaceable &= ~protected[name].to_numpy(dtype=bool)
            if not bool(replaceable.any()):
                counts[name] = 0
                continue
            original = result[name]
            # Cast after substituting, not before: coercing a mapping that contains
            # NA (a source value with no entry) to an integer dtype would fail and
            # silently degrade the whole column to ``object``.
            updated = _coerce_like(original.where(~replaceable, expected), original)
            # Both sides carry the target column's dtype before being stringified, so
            # this cannot repeat the ``13`` vs ``13.0`` comparison bug.
            changed = replaceable & (
                original.astype("string").fillna("") != updated.astype("string").fillna("")
            )
            result[name] = updated
            counts[name] = int(changed.sum())
        return result, counts

    def encoded_quantile_knots(self, feature_name: str) -> np.ndarray:
        """The fitted quantile grid of a numeric column, on the encoded scale.

        These knots are the natural quantization of the encoded axis: consecutive
        knots are one quantile step apart in the interior, so the gap between them
        is *wide* exactly where the raw column has tied values, and -- with
        ``tail_knots`` -- dyadically finer toward the two extremes, where the raw
        quantile function is steepest. The decoder's numeric head uses that gap as a
        bin width, which is what lets a continuous mixture represent a point mass
        and what stops a tail value from being scored against a bin that spans the
        whole tail.
        """

        fitted = self._states[feature_name]
        if not isinstance(fitted, _NumericState):
            raise TypeError(f"{feature_name} is not numeric")
        return fitted.q_knots.copy()

    def encoded_atom_runs(self, feature_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Encoded ``(lower, upper)`` edges of each atom run; empty without atoms.

        Every encoded value strictly inside a run decodes to the same raw value, so
        the run -- not a midpoint bin around its centre -- is that value's likelihood
        bin.
        """

        fitted = self._states[feature_name]
        if not isinstance(fitted, _NumericState):
            raise TypeError(f"{feature_name} is not numeric")
        return fitted.atom_lower.copy(), fitted.atom_upper.copy()

    def encoded_numeric_value(self, feature_name: str, value: float) -> float:
        fitted = self._states[feature_name]
        if not isinstance(fitted, _NumericState):
            raise TypeError(f"{feature_name} is not numeric")
        base = self._base_forward(np.asarray([value], dtype=np.float64), fitted.transform)
        return float(self._encode_base(base, fitted)[0])

    def numeric_transform_knots(self, feature_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Return independent copies of the fitted base-value and encoded grids."""
        fitted = self._states[feature_name]
        if not isinstance(fitted, _NumericState):
            raise TypeError(f"{feature_name} is not numeric")
        return fitted.x_knots.copy(), fitted.q_knots.copy()

    def numeric_atom_interval(self, feature_name: str, value: float = 0.0) -> tuple[float, float]:
        """Encoded preimage of the atom's actual rounded/clipped output.

        An unrounded interior value has zero width. Only real output plateaus
        (rounding, clipping, or the constant ends of the fitted grid) add width.
        Compute once in float64 when constructing a head, not per training batch.
        """
        fitted = self._states[feature_name]
        if not isinstance(fitted, _NumericState):
            raise TypeError(f"{feature_name} is not numeric")
        feature = self.schema.feature(feature_name)
        atom = self.encoded_numeric_value(feature_name, value)
        output = float(self._inverse_numeric(np.asarray([atom]), fitted, feature)[0])
        precision = feature.effective_decimal_places
        lower_raw = upper_raw = output
        if precision is not None:
            factor = 10.0 ** precision
            lower_raw, upper_raw = output - .5 / factor, output + .5 / factor
            if feature.lower is not None and output <= feature.lower:
                upper_raw = (np.floor(output * factor) + .5) / factor
            if feature.upper is not None and output >= feature.upper:
                lower_raw = (np.ceil(output * factor) - .5) / factor
        lower = self.encoded_numeric_value(feature_name, lower_raw)
        upper = self.encoded_numeric_value(feature_name, upper_raw)
        # An atom run is an output plateau too: every point of it decodes to the atom.
        base = self._base_forward(np.asarray([output], dtype=np.float64), fitted.transform)[0]
        run = np.flatnonzero(fitted.atom_values == base)
        if run.size:
            lower = min(lower, float(fitted.atom_lower[run[0]]))
            upper = max(upper, float(fitted.atom_upper[run[0]]))
        endpoints = self._inverse_numeric(np.asarray([-1., 1.]), fitted, feature)
        if output == endpoints[0]:
            lower = -1.0
        if output == endpoints[1]:
            upper = 1.0
        return lower, upper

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
                if state.empty:
                    encoded_states[name]["empty"] = True
            else:
                encoded_states[name] = {
                    "type": "discrete",
                    "categories": list(state.categories),
                    "decoder_strategy": state.decoder_strategy,
                    "frequencies": list(state.frequencies),
                }
        return {
            "schema": self.schema.to_dict(),
            "quantile_knots": self.quantile_knots,
            "tail_knots": self.tail_knots,
            "atom_runs": self.atom_runs,
            "states": encoded_states,
            "derived": {
                name: {
                    "source": state.source,
                    "mapping": state.mapping,
                    "determinism": state.determinism,
                }
                for name, state in self._derived.items()
            },
            "rejected_derived": dict(self._rejected_derived),
        }

    @classmethod
    def from_state_dict(cls, payload: dict[str, Any]) -> TabularPreprocessor:
        schema = DatasetSchema.from_dict(payload["schema"])
        # Fitted knots are stored verbatim, so a checkpoint written before tail knots
        # existed keeps exactly the grid it was trained with; the flag only records
        # how ``fit`` would behave and defaults to the old behaviour for old payloads.
        instance = cls(
            schema,
            quantile_knots=int(payload["quantile_knots"]),
            tail_knots=bool(payload.get("tail_knots", False)),
            # Same convention: the stored knots already carry any atom runs, so the
            # flag only records how ``fit`` behaved.
            atom_runs=bool(payload.get("atom_runs", False)),
        )
        states: dict[str, _NumericState | _DiscreteState] = {}
        for name, state in payload["states"].items():
            if state["type"] == "numeric":
                states[name] = _NumericState(
                    x_knots=np.asarray(state["x_knots"], dtype=np.float64),
                    q_knots=np.asarray(state["q_knots"], dtype=np.float64),
                    transform=state["transform"],
                    empty=bool(state.get("empty", False)),
                )
            else:
                categories = tuple(state["categories"])
                frequencies = tuple(float(value) for value in state.get("frequencies", ()))
                if len(frequencies) != len(categories):
                    # Written before frequencies were recorded: fall back to uniform,
                    # which makes the rarity heuristic a no-op rather than wrong.
                    frequencies = tuple(1.0 / max(1, len(categories)) for _ in categories)
                states[name] = _DiscreteState(
                    categories=categories,
                    category_to_id={
                        category: index + cls.CATEGORY_OFFSET
                        for index, category in enumerate(categories)
                    },
                    decoder_strategy=state.get("decoder_strategy", "exact"),
                    frequencies=frequencies,
                )
        instance._states = states
        # ``.get`` so a state dict written before derived reconstruction still loads.
        instance._derived = {
            name: _DerivedState(
                source=str(item["source"]),
                mapping=dict(item["mapping"]),
                determinism=float(item.get("determinism", 1.0)),
            )
            for name, item in (payload.get("derived") or {}).items()
        }
        instance._rejected_derived = {
            name: float(value) for name, value in (payload.get("rejected_derived") or {}).items()
        }
        instance._fitted = True
        return instance

    @classmethod
    def tail_probabilities(cls, size: int, grid_step: float) -> np.ndarray:
        """Extra quantile levels that resolve the tails the uniform grid cannot.

        The uniform grid puts its outermost knot at ``p = 1 - grid_step`` (``255/256``
        by default) and the next one at the sample maximum, so the whole top
        ``grid_step`` of the distribution is one *linear* segment. On a heavy-tailed
        column that segment is enormous: for the credit-card ``Amount`` column it runs
        from 1,641 to 25,691. Any encoded value that lands in the top bin -- and the
        sampler puts 2-5x the real share there, because a mixture component whose
        mean overshoots the edge is truncated back onto it -- decodes to a value
        spread evenly across that range. Measured on run 20260917: 2.2% of generated
        rows above the top knot against 0.4% real, mean 15,213 against 2,718, and a
        standard-deviation ratio of 9.8. The same mechanism gave every V-column a
        3-13x std ratio and left ``creditcard`` with 13% association retention while
        its *rank* correlations retained 64%.

        The fix is resolution where the quantile function is steep. Knots are added at
        ranks ``1, 2, 4, 8, ...`` from each end -- dyadic in rank, so they thin out
        toward the interior exactly the way a heavy tail does on a log scale -- until
        they meet the uniform grid. The encoded axis is unchanged in the interior and
        the marginal stays uniform on ``[-1, 1]``; only the piecewise-linear CDF gets
        more faithful in the tails. The decoder inherits the finer bins through
        ``encoded_quantile_knots``, and a bin can never be narrower than
        ``MINIMUM_TAIL_STEP`` in probability. Rank 1 is the maximum itself, which the
        grid already holds; rank 2 is the knot that stops a top-bin value from being
        interpolated toward an outlier maximum.
        """

        if size <= 0:
            return np.zeros(0, dtype=np.float64)
        rank = 1
        # On a very large sample rank 1 would be finer than the head can resolve.
        while rank / size < cls.MINIMUM_TAIL_STEP:
            rank *= 2
        levels: list[float] = []
        while rank / size < grid_step:
            levels.extend((rank / size, 1.0 - rank / size))
            rank *= 2
        return np.asarray(levels, dtype=np.float64)

    def _fit_numeric(self, series: pd.Series, feature: FeatureSpec) -> _NumericState:
        raw = self._date_values(series, feature) if feature.is_date else numeric_values(series, feature)
        observed = raw.dropna().to_numpy(dtype=np.float64)
        if observed.size == 0:
            if feature.is_date and feature.nullable:
                anchor = next((bound for bound in (feature.lower, feature.upper) if bound is not None), 0.0)
                return _NumericState(
                    np.asarray([anchor - 1e-6, anchor + 1e-6]),
                    np.asarray([-1.0, 1.0]),
                    feature.transform,
                    empty=True,
                )
            raise ValueError(f"Numeric feature {feature.name!r} has no observed training values")
        transformed = self._base_forward(observed, feature.transform)
        grid_size = min(self.quantile_knots, observed.size)
        probability_knots = np.linspace(0.0, 1.0, grid_size)
        # A sample smaller than the grid already has a knot per observation, and a
        # rank-1 level would sit a hair from the grid's own second knot.
        if self.tail_knots and observed.size > self.quantile_knots:
            probability_knots = np.unique(
                np.concatenate(
                    (probability_knots, self.tail_probabilities(observed.size, 1.0 / (grid_size - 1)))
                )
            )
        x_knots = np.quantile(transformed, probability_knots)
        atom_knots = (
            self._atom_run_knots(transformed, probability_knots, x_knots, 1.0 / (grid_size - 1))
            if self.atom_runs and grid_size > 1 else None
        )
        if atom_knots is not None:
            return _NumericState(
                x_knots=atom_knots[0], q_knots=atom_knots[1], transform=feature.transform
            )
        x_knots, unique_indices = np.unique(x_knots, return_index=True)
        q_knots = probability_knots[unique_indices] * 2.0 - 1.0
        if x_knots.size == 1:
            x_knots = np.asarray([x_knots[0] - 1e-6, x_knots[0] + 1e-6])
            q_knots = np.asarray([-1.0, 1.0])
        return _NumericState(x_knots=x_knots, q_knots=q_knots, transform=feature.transform)

    @staticmethod
    def _atom_run_knots(
        transformed: np.ndarray,
        probability_knots: np.ndarray,
        grid_values: np.ndarray,
        grid_step: float,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Knots that give every heavy tied value its own encoded run.

        Without this, ``np.unique`` keeps only the *first* knot of a tie: the value
        encodes at the left edge of its quantile run, and the inverse interpolates
        linearly across the whole run toward the next distinct value. On Adult's
        ``hours-per-week`` the 50-hour tie (9.1% of rows) owns the encoded interval
        [0.609, 0.781], which decodes to 50 -> 52, so anything the decoder draws in
        the upper three quarters of the tie's own bin comes out as 51 or 52. Measured
        on run 20260923-171525: 50 h at 3.2% against a real 9.1%, while 51 h -- 0.09%
        of real rows -- was the column's third most common value at 5.0%; 60 h 0.5%
        vs 4.3%; capital-gain's 15024 (1.1% real) never generated at all. The 40-hour
        spike survived only because the model happens to draw it very sharply.

        Here a value whose empirical mass is at least one grid step (so the uniform
        grid would collapse knots on it) and that occurs at least twice becomes an
        atom with two knots, ``(v, 2F(v-)-1)`` and ``(v, 2F(v)-1)``: the generalized
        inverse of the empirical CDF. It encodes at the run's centre and every
        encoded value inside the run decodes to exactly ``v``; the decoder's
        likelihood bin for it is the run itself (``MixtureLogisticHead.bin_edges``).
        Grid knots between atoms are kept, so continuous stretches still interpolate.

        Returns ``None`` when the column has no such atom, so purely continuous
        columns keep the legacy knots bit for bit.
        """

        values, counts = np.unique(transformed, return_counts=True)
        if values.size < 2:
            return None
        total = transformed.size
        heavy = (counts >= 2) & (counts / total >= grid_step)
        if not heavy.any():
            return None
        # Both edges from integer counts, so adjacent atoms share their boundary
        # bit for bit (a float subtraction can put the next lower edge below it).
        cumulative = np.cumsum(counts)
        upper_probability = cumulative / total
        lower_probability = (cumulative - counts) / total
        atoms = values[heavy]
        atom_lower = lower_probability[heavy] * 2.0 - 1.0
        atom_upper = upper_probability[heavy] * 2.0 - 1.0
        # Consecutive atoms (most count columns) meet at one level; the inverse is a
        # step there, which a strictly increasing grid represents as a sliver.
        shared = np.concatenate(([False], atom_lower[1:] <= atom_upper[:-1]))
        atom_lower = np.where(
            shared, np.concatenate(([0.0], atom_upper[:-1])) + TabularPreprocessor.ATOM_STEP_GAP,
            atom_lower,
        )
        grid_q = probability_knots * 2.0 - 1.0
        # A grid knot survives only strictly between two atoms in *both* coordinates.
        # ``np.quantile`` interpolates order statistics, so a knot within ~1/n of a
        # run edge can carry a value just past the atom while its level is still
        # inside the run; keeping it would make the map non-monotone.
        position = np.searchsorted(atoms, grid_values, side="left")
        on_atom = (position < atoms.size) & (
            atoms[np.minimum(position, atoms.size - 1)] == grid_values
        )
        previous = position - 1
        above_previous = (previous < 0) | (
            grid_q > atom_upper[np.maximum(previous, 0)]
        )
        below_next = (position >= atoms.size) | (
            grid_q < atom_lower[np.minimum(position, atoms.size - 1)]
        )
        keep = ~on_atom & above_previous & below_next
        x = np.concatenate((grid_values[keep], atoms, atoms))
        q = np.concatenate((grid_q[keep], atom_lower, atom_upper))
        order = np.lexsort((x, q))
        x, q = x[order], q[order]
        # Light ties that still land on two grid knots keep their first knot, as
        # ``np.unique`` did; atoms contribute exactly two knots with distinct levels.
        first = np.concatenate(([True], np.diff(q) > 0))
        x, q = x[first], q[first]
        single = np.concatenate(([True], (np.diff(x) > 0) | np.isin(x[1:], atoms)))
        x, q = x[single], q[single]
        if np.any(np.diff(x) < 0) or np.any(np.diff(q) <= 0):  # pragma: no cover - invariant
            raise AssertionError("atom-run knots are not monotone")
        return x, q

    @staticmethod
    def _date_values(series: pd.Series, feature: FeatureSpec) -> pd.Series:
        days = numeric_values(series, feature)
        invalid = series.notna() & days.isna()
        if invalid.any():
            examples = series[invalid].astype(str).unique()[:5].tolist()
            raise ValueError(
                f"Column {feature.name!r} contains invalid dates "
                f"(expected {feature.date_format}): {examples}"
            )
        return days

    def _fit_derived(self, frame: pd.DataFrame) -> None:
        """Learn a lookup for every ``role: derived`` column with a modeled source.

        A declared ``derived_mapping`` constraint is authoritative when present; other
        columns get a mapping learned from the training split, which is what makes
        ``derived_from`` useful on datasets that never wrote a mapping by hand.
        """

        declared: dict[tuple[str, str], dict[str, Any]] = {}
        for constraint in self.schema.constraints:
            if constraint.kind != "derived_mapping":
                continue
            source = str(constraint.parameters["source"])
            target = str(constraint.parameters["target"])
            declared[(source, target)] = {
                str(key): value for key, value in constraint.parameters["mapping"].items()
            }
        modeled = set(self.schema.column_names)
        self._derived = {}
        self._rejected_derived = {}
        for feature in self.schema.features:
            source = feature.derived_from
            if feature.role is not FeatureRole.DERIVED or not source or source not in modeled:
                continue
            mapping = declared.get((source, feature.name))
            if mapping is None:
                mapping, determinism = self._learn_mapping(frame[source], frame[feature.name])
            else:
                determinism = self._mapping_agreement(
                    frame[source], frame[feature.name], mapping
                )
            if not mapping:
                continue
            if determinism < self.DERIVED_DETERMINISM:
                self._rejected_derived[feature.name] = determinism
                continue
            self._derived[feature.name] = _DerivedState(
                source=source, mapping=mapping, determinism=determinism
            )

    @staticmethod
    def _learn_mapping(
        source: pd.Series, target: pd.Series
    ) -> tuple[dict[str, Any], float]:
        pairs = pd.DataFrame(
            {"source": source.astype("string"), "target": target}
        ).dropna()
        if pairs.empty:
            return {}, 0.0
        mapping: dict[str, Any] = {}
        agreed = 0
        for key, group in pairs.groupby("source", observed=True)["target"]:
            counts = group.value_counts()
            mapping[str(key)] = counts.index[0]
            agreed += int(counts.iloc[0])
        return mapping, agreed / len(pairs)

    @staticmethod
    def _mapping_agreement(
        source: pd.Series, target: pd.Series, mapping: dict[str, Any]
    ) -> float:
        expected = source.astype("string").map(mapping)
        comparable = expected.notna() & target.notna()
        if not bool(comparable.any()):
            return 0.0
        coerced = _coerce_like(expected, target)
        matches = comparable & (
            coerced.astype("string") == target.astype("string")
        )
        return float(matches.sum()) / float(comparable.sum())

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
        observed_counts = series.dropna().astype(str).value_counts()
        total = float(observed_counts.sum()) or 1.0
        # Counting has to tolerate the same respelling the lookup does. Declaring
        # int-spelled categories for a column pandas typed as float would otherwise
        # score every frequency at 0 -- silently, and the masking curriculum reads
        # these to decide which values are rare.
        canonical_counts: dict[str, float] = {}
        for spelling, count in observed_counts.items():
            canonical_counts[canonical_key(spelling)] = canonical_counts.get(
                canonical_key(spelling), 0.0
            ) + float(count)
        frequencies = tuple(
            float(
                observed_counts.get(
                    category, canonical_counts.get(canonical_key(category), 0)
                )
            )
            / total
            for category in categories
        )
        return _DiscreteState(
            categories=categories,
            category_to_id={
                category: index + self.CATEGORY_OFFSET for index, category in enumerate(categories)
            },
            decoder_strategy=decoder_strategy,
            frequencies=frequencies,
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
        transformed = self._encode_base(base, state)
        transformed[missing] = 0.0
        return transformed.astype(np.float32)

    @staticmethod
    def _encode_base(base: np.ndarray, state: _NumericState) -> np.ndarray:
        """Forward quantile map; an atom encodes at the centre of its run.

        Without atoms this is exactly the historical ``np.interp``. With atoms the
        base grid has zero-width segments, so interpolation is done explicitly: a
        value strictly between two distinct knots interpolates from the *upper*
        level of the left knot to the *lower* level of the right one, which keeps
        the map continuous up to each run and monotone across it.
        """

        base = np.asarray(base, dtype=np.float64)
        if state.atom_values.size == 0:
            return np.interp(base, state.x_knots, state.q_knots)
        distinct = np.concatenate(([True], np.diff(state.x_knots) > 0))
        x = state.x_knots[distinct]
        # Level used when a distinct knot is the right / left end of a segment.
        as_right_end = state.q_knots[distinct]
        last = np.concatenate((distinct[1:], [True]))
        as_left_end = state.q_knots[last]
        # ``_NumericState`` never derives atoms from a single distinct value, so there
        # are at least two distinct knots and one segment here.
        segment = np.clip(np.searchsorted(x, base, side="right") - 1, 0, x.size - 2)
        width = x[segment + 1] - x[segment]
        fraction = np.clip((base - x[segment]) / width, 0.0, 1.0)
        start = as_left_end[segment]
        encoded = start + fraction * (as_right_end[segment + 1] - start)
        encoded = np.where(base <= x[0], as_right_end[0], encoded)
        encoded = np.where(base >= x[-1], as_left_end[-1], encoded)
        index = np.clip(np.searchsorted(state.atom_values, base), 0, state.atom_values.size - 1)
        hit = state.atom_values[index] == base
        centre = 0.5 * (state.atom_lower[index] + state.atom_upper[index])
        return np.where(hit, centre, encoded)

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
        # Resolve each *distinct* spelling once rather than once per row. Beyond the
        # obvious saving, this is what makes the canonical fallback affordable:
        # ``canonical_key`` builds a one-element Series per call, which would be
        # ruinous across 284k rows but is trivial across a handful of categories.
        filled = np.where(missing, "", text.to_numpy(dtype=object)).astype(str)
        uniques, inverse = np.unique(filled, return_inverse=True)
        table = np.empty(len(uniques), dtype=np.float32)
        for position, spelling in enumerate(uniques):
            identifier = state.category_to_id.get(spelling)
            if identifier is None:
                # Exact match first, so nothing that already resolved can change.
                # The fallback catches a category respelled by dtype inference:
                # blanking one cell of an int64 column makes it float64, and every
                # surviving "0" arrives as "0.0". Without this, an ordinary CSV with
                # a missing value in an int-coded categorical column is unusable.
                identifier = state.canonical_to_id.get(
                    canonical_key(spelling), self.UNKNOWN_ID
                )
            table[position] = identifier
        encoded = table[inverse.reshape(-1)]
        encoded[missing] = self.MISSING_ID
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
