"""Schema-driven condition specs: validation and expansion into model calls.

A generation request is a list of *scenarios*; each scenario asks for ``rows`` rows
under a set of per-column conditions. Four operators exist, and which ones a column
accepts is decided by its schema, never by its name:

==============  ==========================  ==========================================
operator        allowed on                  value
==============  ==========================  ==========================================
``equals``      every column                one vocabulary entry / one in-domain number
``in``          discrete columns            a non-empty subset of the vocabulary
                                            (+ optional weights)
``between``     numeric columns             ``[min, max]`` inside the column's domain
``missing``     nullable columns only       --
==============  ==========================  ==========================================

The model conditions on *exact* cell values. ``equals`` and ``missing`` map onto that
directly. The set-valued operators (``in``, ``between``) need a strategy:

* ``marginal`` (default): every row gets one concrete value, drawn from the reference
  marginal restricted to the set (``in`` uses the chosen weights, or training
  frequencies), and the model conditions on it exactly. Always fast, always returns the
  requested row count. It does **not** let the other conditions shape the drawn value:
  ``age between 18 and 25`` together with ``education in {Doctorate}`` draws ages from
  the overall 18-25 marginal, not from the (rare) young-doctorate distribution.
* ``filter``: only ``equals``/``missing`` go to the model; rows are then kept only when
  they satisfy every set-valued condition, redrawing until the scenario is full. This
  samples the model's own joint conditional exactly, but it costs roughly
  ``1 / acceptance`` draws and may return fewer rows than requested when the set is rare.

Validation mirrors, and is stricter than, ``tabjepa.synthesis``: categories must be in
the fitted vocabulary (matched dtype-insensitively and normalised to its spelling),
numbers must lie inside the training range and declared bounds at the column's output
precision, and conditions that contradict a declared constraint are rejected up front.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from tabjepa_studio.reference import Reference
from tabjepa_studio.schema_view import numeric_domain

OPERATORS = ("equals", "in", "between", "missing")
STRATEGIES = ("marginal", "filter")
MAX_SCENARIOS = 50


class ConditionError(ValueError):
    """A user-facing validation failure (maps to HTTP 422)."""


@dataclass(frozen=True)
class Condition:
    column: str
    op: str
    value: Any = None
    values: tuple[Any, ...] = ()
    weights: tuple[float, ...] = ()
    low: float | None = None
    high: float | None = None

    @property
    def set_valued(self) -> bool:
        return self.op in ("in", "between")

    def matches(self, series: pd.Series) -> np.ndarray:
        """Row mask for the ``filter`` strategy (set-valued operators only)."""

        if self.op == "in":
            from tabjepa.canonical import canonical_key

            from tabjepa_studio.vocab import canonical_series

            allowed = {canonical_key(value) for value in self.values}
            return (series.notna() & canonical_series(series).isin(allowed)).to_numpy(bool)
        if self.op == "between":
            numeric = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
            with np.errstate(invalid="ignore"):
                return np.isfinite(numeric) & (numeric >= self.low) & (numeric <= self.high)
        raise AssertionError(self.op)

    def describe(self) -> str:
        if self.op == "equals":
            return f"{self.column} = {self.value}"
        if self.op == "missing":
            return f"{self.column} is missing"
        if self.op == "in":
            return f"{self.column} in {{{', '.join(map(str, self.values))}}}"
        return f"{self.low} <= {self.column} <= {self.high}"


@dataclass
class Scenario:
    name: str
    rows: int
    conditions: list[Condition] = field(default_factory=list)

    @property
    def fixed(self) -> dict[str, Any]:
        """Conditions the model takes verbatim; ``None`` is an explicit missing cell."""

        return {
            item.column: (None if item.op == "missing" else item.value)
            for item in self.conditions
            if not item.set_valued
        }

    @property
    def set_conditions(self) -> list[Condition]:
        return [item for item in self.conditions if item.set_valued]


@dataclass
class GenerationSpec:
    scenarios: list[Scenario]
    strategy: str = "marginal"
    add_scenario_column: bool = False

    @property
    def total_rows(self) -> int:
        return sum(item.rows for item in self.scenarios)


# ---------------------------------------------------------------------- parsing
def _number(raw: Any, where: str) -> float:
    if isinstance(raw, bool):
        raise ConditionError(f"{where}: expected a number, got a boolean")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ConditionError(f"{where}: expected a number, got {raw!r}") from None
    if not math.isfinite(value):
        raise ConditionError(f"{where}: must be finite")
    return value


def _check_in_domain(value: float, domain: dict[str, Any], where: str) -> float:
    decimals = domain["decimals"]
    if decimals is not None:
        rounded = round(value, decimals)
        if abs(rounded - value) > 1e-9:
            raise ConditionError(f"{where}: at most {decimals} decimal place(s) allowed; got {value}")
        value = rounded
    if value < domain["min"] - 1e-9 or value > domain["max"] + 1e-9:
        raise ConditionError(
            f"{where}: {value} is outside the allowed range [{domain['min']}, {domain['max']}] "
            "(training range intersected with declared bounds)"
        )
    return int(value) if decimals == 0 else value


def _resolve_category(value: Any, vocabulary: list[str], where: str) -> str:
    from tabjepa.canonical import canonical_key

    if value is None:
        raise ConditionError(f"{where}: a value is required")
    text = str(value)
    if text in vocabulary:
        return text
    matches = [item for item in vocabulary if canonical_key(item) == canonical_key(value)]
    if len(matches) == 1:
        return matches[0]
    preview = ", ".join(vocabulary[:12]) + (" ..." if len(vocabulary) > 12 else "")
    raise ConditionError(f"{where}: {value!r} is not in the model's vocabulary ({preview})")


def parse_condition(preprocessor: Any, payload: dict[str, Any], where: str) -> Condition:
    if not isinstance(payload, dict):
        raise ConditionError(f"{where}: each condition must be an object")
    column = payload.get("column")
    schema = preprocessor.schema
    if column not in schema.column_names:
        raise ConditionError(f"{where}: unknown column {column!r}")
    feature = schema.feature(column)
    op = payload.get("op", "equals")
    if op not in OPERATORS:
        raise ConditionError(f"{where}: unknown operator {op!r}; expected one of {OPERATORS}")
    where = f"{where} ({column})"

    if op == "missing":
        if not feature.nullable:
            raise ConditionError(f"{where}: column is not nullable, so it cannot be conditioned on missing")
        return Condition(column, op)

    if feature.is_numeric:
        domain = numeric_domain(preprocessor, column)
        if op == "equals":
            return Condition(column, op, value=_check_in_domain(_number(payload.get("value"), where), domain, where))
        if op == "between":
            low = _number(payload.get("min"), f"{where} min")
            high = _number(payload.get("max"), f"{where} max")
            if low > high:
                raise ConditionError(f"{where}: min ({low}) is greater than max ({high})")
            if low < domain["min"] - 1e-9 or high > domain["max"] + 1e-9:
                raise ConditionError(
                    f"{where}: [{low}, {high}] must lie inside [{domain['min']}, {domain['max']}]"
                )
            decimals = domain["decimals"]
            if decimals is not None:
                factor = 10.0 ** decimals
                if math.ceil(low * factor - 1e-9) > math.floor(high * factor + 1e-9):
                    raise ConditionError(
                        f"{where}: no value with {decimals} decimal place(s) lies in [{low}, {high}]"
                    )
            return Condition(column, op, low=low, high=high)
        raise ConditionError(f"{where}: operator {op!r} is not available for numeric columns")

    vocabulary = list(preprocessor.categories(column))
    if op == "equals":
        return Condition(column, op, value=_resolve_category(payload.get("value"), vocabulary, where))
    if op == "in":
        raw_values = payload.get("values")
        if not isinstance(raw_values, list) or not raw_values:
            raise ConditionError(f"{where}: 'in' needs a non-empty list of values")
        resolved: list[str] = []
        for item in raw_values:
            category = _resolve_category(item, vocabulary, where)
            if category not in resolved:
                resolved.append(category)
        raw_weights = payload.get("weights")
        weights: tuple[float, ...] = ()
        if raw_weights not in (None, []):
            if not isinstance(raw_weights, list) or len(raw_weights) != len(raw_values):
                raise ConditionError(f"{where}: weights must be a list parallel to values")
            if len(resolved) != len(raw_values):
                raise ConditionError(f"{where}: values contain duplicates; weights are ambiguous")
            weights = tuple(_number(item, f"{where} weight") for item in raw_weights)
            if any(item < 0 for item in weights) or sum(weights) <= 0:
                raise ConditionError(f"{where}: weights must be non-negative and not all zero")
        return Condition(column, op, values=tuple(resolved), weights=weights)
    raise ConditionError(f"{where}: operator {op!r} is not available for discrete columns")


def _check_constraints(preprocessor: Any, scenario: Scenario, where: str) -> None:
    """Reject scenario conditions that contradict a declared constraint.

    Only *fixed* conditions can be checked exactly; a set-valued condition is checked
    against its whole set (every member must be compatible), which is what lets the
    marginal strategy draw any member without producing an invalid row.
    """

    from tabjepa.canonical import canonical_key

    by_column = {item.column: item for item in scenario.conditions}

    def possible(column: str) -> set[str] | None:
        """Canonical values a column may take under the scenario, or None if free."""

        item = by_column.get(column)
        if item is None:
            return None
        if item.op == "missing":
            return {""}
        if item.op == "equals":
            return {canonical_key(item.value)}
        if item.op == "in":
            return {canonical_key(value) for value in item.values}
        return None  # between: numeric ranges are not used as constraint sources

    schema = preprocessor.schema
    derived = {name: state for name, state in preprocessor._derived.items()}  # noqa: SLF001
    for constraint in schema.constraints:
        params = constraint.parameters
        if constraint.kind == "derived_mapping":
            source, target, mapping = str(params["source"]), str(params["target"]), params["mapping"]
            _check_mapping(possible(source), by_column.get(target), mapping, constraint.name, where)
        elif constraint.kind == "conditional_missing":
            source = str(params["if"]["column"])
            target = str(params["target"])
            trigger = canonical_key(params["if"]["equals"])
            source_values = possible(source)
            target_item = by_column.get(target)
            if target_item is None or target_item.op == "missing":
                continue
            source_item = by_column.get(source)
            if source_values is None and source_item is not None and source_item.op == "between":
                # A numeric trigger inside the range could be drawn for some rows.
                try:
                    number = float(params["if"]["equals"])
                except (TypeError, ValueError):
                    number = math.nan
                if source_item.low <= number <= source_item.high:  # type: ignore[operator]
                    raise ConditionError(
                        f"{where}: the range for {source} includes {params['if']['equals']}, which requires "
                        f"{target} to be missing (constraint {constraint.name!r}); exclude it from the range "
                        f"or condition {target} as missing"
                    )
                continue
            if source_values is None:
                continue
            if trigger in source_values:
                raise ConditionError(
                    f"{where}: '{source} = {params['if']['equals']}' requires {target} to be missing "
                    f"(constraint {constraint.name!r}); condition {target} as missing or drop that value"
                )
    for target, state in derived.items():
        if any(c.kind == "derived_mapping" and str(c.parameters["target"]) == target for c in schema.constraints):
            continue  # already checked with the declared mapping
        _check_mapping(possible(state.source), by_column.get(target), state.mapping, f"derived:{target}", where)


def _check_mapping(
    source_values: set[str] | None,
    target_item: Condition | None,
    mapping: dict[str, Any],
    name: str,
    where: str,
) -> None:
    from tabjepa.canonical import canonical_key

    if source_values is None or target_item is None or target_item.op == "missing":
        return
    lookup = {canonical_key(key): canonical_key(value) for key, value in mapping.items()}
    if target_item.op == "equals":
        allowed_targets = {canonical_key(target_item.value)}
    elif target_item.op == "in":
        allowed_targets = {canonical_key(value) for value in target_item.values}
    elif target_item.op == "between":
        allowed_targets = None
    else:
        return
    for source in source_values:
        expected = lookup.get(source)
        if expected is None:
            continue
        if allowed_targets is not None:
            ok = expected in allowed_targets
        else:
            try:
                number = float(expected)
            except ValueError:
                number = math.nan
            ok = target_item.low <= number <= target_item.high  # type: ignore[operator]
        if not ok:
            raise ConditionError(
                f"{where}: {target_item.column} must follow its source through mapping {name!r}; "
                f"source value {source!r} implies {target_item.column} = {expected!r}"
            )


def parse_generation(preprocessor: Any, payload: dict[str, Any], max_rows: int) -> GenerationSpec:
    if not isinstance(payload, dict):
        raise ConditionError("request body must be an object")
    strategy = payload.get("strategy", "marginal")
    if strategy not in STRATEGIES:
        raise ConditionError(f"strategy must be one of {STRATEGIES}")
    raw_scenarios = payload.get("scenarios")
    if raw_scenarios is None:
        raw_scenarios = [{"name": "unconditional", "rows": payload.get("rows", 100), "conditions": []}]
    if not isinstance(raw_scenarios, list) or not raw_scenarios:
        raise ConditionError("scenarios must be a non-empty list")
    if len(raw_scenarios) > MAX_SCENARIOS:
        raise ConditionError(f"at most {MAX_SCENARIOS} scenarios per request")
    scenarios: list[Scenario] = []
    for index, raw in enumerate(raw_scenarios):
        where = f"scenario {index + 1}"
        if not isinstance(raw, dict):
            raise ConditionError(f"{where}: must be an object")
        rows = raw.get("rows")
        if (
            isinstance(rows, bool)
            or not isinstance(rows, (int, float))
            or not math.isfinite(rows)
            or int(rows) != rows
            or rows <= 0
        ):
            raise ConditionError(f"{where}: rows must be a positive integer")
        name = str(raw.get("name") or f"scenario-{index + 1}")
        conditions = [
            parse_condition(preprocessor, item, f"{where} condition {position + 1}")
            for position, item in enumerate(raw.get("conditions") or [])
        ]
        seen: set[str] = set()
        for item in conditions:
            if item.column in seen:
                raise ConditionError(f"{where}: column {item.column!r} is conditioned more than once")
            seen.add(item.column)
        scenario = Scenario(name=name, rows=int(rows), conditions=conditions)
        _check_constraints(preprocessor, scenario, where)
        scenarios.append(scenario)
    spec = GenerationSpec(
        scenarios=scenarios,
        strategy=strategy,
        add_scenario_column=bool(payload.get("add_scenario_column", False)),
    )
    if spec.total_rows > max_rows:
        raise ConditionError(f"requested {spec.total_rows:,} rows; the server limit is {max_rows:,}")
    return spec


# -------------------------------------------------------------------- expansion
def _allocate(count: int, weights: np.ndarray) -> np.ndarray:
    """Largest-remainder allocation of ``count`` rows to categories by ``weights``."""

    shares = weights / weights.sum() * count
    base = np.floor(shares).astype(int)
    remainder = count - int(base.sum())
    if remainder:
        order = np.argsort(-(shares - base), kind="stable")
        base[order[:remainder]] += 1
    return base


def marginal_frame(
    scenario: Scenario,
    preprocessor: Any,
    reference: Reference,
    rng: np.random.Generator,
) -> pd.DataFrame | None:
    """Per-row condition frame for the ``marginal`` strategy, or ``None`` if all fixed.

    ``None`` lets the caller pass a broadcast mapping, which is what the CLI does for
    ``--conditions`` and avoids materialising identical rows.
    """

    set_conditions = scenario.set_conditions
    if not set_conditions:
        return None
    columns: dict[str, Any] = {name: [value] * scenario.rows for name, value in scenario.fixed.items()}
    for item in set_conditions:
        if item.op == "in":
            if item.weights:
                weights = np.asarray(item.weights, dtype=np.float64)
            else:
                # Training-split frequencies stored in the checkpoint (exact, always present).
                vocabulary = list(preprocessor.categories(item.column))
                frequencies = dict(zip(vocabulary, preprocessor.category_frequencies(item.column)))
                weights = np.asarray([frequencies.get(value, 0.0) for value in item.values], dtype=np.float64)
                if weights.sum() <= 0:
                    weights = np.ones(len(item.values))
            counts = _allocate(scenario.rows, weights)
            assigned = np.repeat(np.asarray(item.values, dtype=object), counts)
            columns[item.column] = rng.permutation(assigned).tolist()
        else:
            assert item.low is not None and item.high is not None
            values = reference.draw_between(item.column, item.low, item.high, scenario.rows, rng)
            decimals = preprocessor.schema.feature(item.column).effective_decimal_places
            columns[item.column] = values.astype(np.int64).tolist() if decimals == 0 else values.tolist()
    frame = pd.DataFrame(columns)
    # Values are drawn column by column, so a derived target drawn from its own range
    # need not agree with the source drawn for the same row -- and the library rejects a
    # condition row that contradicts a mapping. Validation guaranteed every source value
    # maps inside the target's condition, so rebuilding the target from the source keeps
    # every row within what the user asked for.
    from tabjepa.canonical import canonical_key

    for source, target, mapping in _mappings(preprocessor):
        if source not in frame.columns or target not in frame.columns:
            continue
        exact = {str(key): value for key, value in mapping.items()}
        canonical = {canonical_key(key): value for key, value in mapping.items()}

        resolved: dict[str, Any] = {}

        def follow(raw: Any, current: Any) -> Any:
            if raw is None or (not isinstance(raw, str) and pd.isna(raw)):
                return current
            text = str(raw)
            if text not in resolved:  # canonical_key is costly; resolve each spelling once
                resolved[text] = exact.get(text, canonical.get(canonical_key(raw)))
            value = resolved[text]
            return current if value is None else value

        frame[target] = [follow(raw, current) for raw, current in zip(frame[source], frame[target], strict=True)]
    return frame


def _mappings(preprocessor: Any) -> list[tuple[str, str, dict[str, Any]]]:
    """Declared ``derived_mapping`` constraints plus learned derived columns."""

    result: list[tuple[str, str, dict[str, Any]]] = []
    declared: set[str] = set()
    for constraint in preprocessor.schema.constraints:
        if constraint.kind == "derived_mapping":
            params = constraint.parameters
            result.append((str(params["source"]), str(params["target"]), dict(params["mapping"])))
            declared.add(str(params["target"]))
    for target, state in preprocessor._derived.items():  # noqa: SLF001
        if target not in declared:
            result.append((state.source, target, dict(state.mapping)))
    return result


def filter_rows(frame: pd.DataFrame, conditions: list[Condition]) -> np.ndarray:
    keep = np.ones(len(frame), dtype=bool)
    for item in conditions:
        keep &= item.matches(frame[item.column])
    return keep


# ------------------------------------------------------------ conditions CSV mode
def check_condition_frame(preprocessor: Any, frame: pd.DataFrame, max_rows: int) -> list[str]:
    """Pre-validate a per-row conditions CSV with the same rules the library applies.

    Blanks the cells that match a column's declared ``missing_values`` (in place) and
    returns warnings. Raises :class:`ConditionError` listing every problem, with
    1-based data-row numbers, so a file never fails half-way through a run.
    """

    from tabjepa_studio.csv_inspect import constraint_conflicts
    from tabjepa_studio.vocab import apply_declared_missing, resolve_discrete

    schema = preprocessor.schema
    if frame.empty or len(frame.columns) == 0:
        raise ConditionError("the conditions CSV has no rows or no columns")
    if len(frame) > max_rows:
        raise ConditionError(f"the conditions CSV has {len(frame):,} rows; the server limit is {max_rows:,}")
    unknown = [name for name in frame.columns if name not in schema.column_names]
    if unknown:
        raise ConditionError(f"unknown columns (not in the model schema): {unknown}")
    warnings = [
        f"{name}: {count} cell(s) match declared missing-value tokens and are conditioned as missing"
        for name, count in apply_declared_missing(schema, frame).items()
    ]

    def rows_of(mask: np.ndarray) -> list[int]:
        return (np.flatnonzero(mask)[:5] + 1).tolist()

    problems: list[str] = []
    for name in frame.columns:
        feature = schema.feature(name)
        series = frame[name]
        missing = series.isna().to_numpy()
        if missing.any() and not feature.nullable:
            problems.append(
                f"{name}: blank cells mean 'condition on missing', but the column is not nullable (rows {rows_of(missing)})"
            )
        if feature.is_numeric:
            domain = numeric_domain(preprocessor, name)
            numeric = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
            non_numeric = ~missing & np.isnan(numeric)
            if non_numeric.any():
                problems.append(f"{name}: non-numeric values (rows {rows_of(non_numeric)})")
            with np.errstate(invalid="ignore"):
                outside = ~missing & ((numeric < domain["min"] - 1e-9) | (numeric > domain["max"] + 1e-9))
            if outside.any():
                problems.append(
                    f"{name}: {int(outside.sum())} value(s) outside [{domain['min']:g}, {domain['max']:g}] (rows {rows_of(outside)})"
                )
            if domain["decimals"] is not None:
                with np.errstate(invalid="ignore"):
                    precise = ~missing & ~np.isnan(numeric) & ~np.isclose(
                        numeric, np.round(numeric, domain["decimals"]), rtol=0, atol=1e-9
                    )
                if precise.any():
                    problems.append(
                        f"{name}: at most {domain['decimals']} decimal place(s) allowed (rows {rows_of(precise)})"
                    )
        else:
            _resolved, bad = resolve_discrete(preprocessor, name, series)
            if bad.any():
                examples = series[bad].astype(str).unique()[:8].tolist()
                problems.append(f"{name}: values not in the vocabulary {examples} (rows {rows_of(bad)})")
    if not problems:
        for constraint, target, conflict in constraint_conflicts(preprocessor, frame):
            problems.append(
                f"{int(conflict.sum())} row(s) contradict constraint {constraint.name!r} on {target} (rows {rows_of(conflict)})"
            )
    if problems:
        raise ConditionError("; ".join(problems))
    return warnings
