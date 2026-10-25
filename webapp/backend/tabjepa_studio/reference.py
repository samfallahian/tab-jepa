"""A real-data reference distribution for a checkpoint, used for context and comparison.

Two sources, best first:

1. ``holdout``: the ``holdout.csv`` the training run wrote next to the checkpoint (the
   test split -- real rows the model never trained on). Exact marginals, including
   point masses and missing rates.
2. ``quantile_grid``: reconstructed from the fitted preprocessor alone. Discrete shares
   are the exact training-split frequencies stored in the checkpoint. Numeric columns
   are approximated by decoding an equal-probability grid through the fitted quantile
   knots; this is faithful for smooth columns but smears heavily tied values (a column
   where 46% of rows are exactly 40 is stored as a knot run that ``np.unique`` collapsed),
   so it is labelled approximate in the UI.

The reference is only ever used for display and for the ``between`` condition's
marginal draw -- never to alter what the model generates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

GRID_POINTS = 4001
HISTOGRAM_BINS = 24
MAX_INTEGER_BINS = 40


def histogram_edges(preprocessor: Any, name: str, low: float, high: float) -> np.ndarray:
    """Fixed bin edges for a numeric column, shared by reference and generated data.

    Integer columns with a short range get one bin per value; ``log1p`` columns get
    bins that are even in ``sign * log1p`` space so a heavy tail does not crush the
    body into one bar; everything else gets even linear bins.
    """

    feature = preprocessor.schema.feature(name)
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        centre = low if np.isfinite(low) else 0.0
        return np.array([centre - 0.5, centre + 0.5])
    if feature.effective_decimal_places == 0 and high - low + 1 <= MAX_INTEGER_BINS:
        return np.arange(np.floor(low) - 0.5, np.ceil(high) + 1.0, 1.0)
    if str(feature.transform).startswith("log1p"):
        forward = np.sign([low, high]) * np.log1p(np.abs([low, high]))
        grid = np.linspace(forward[0], forward[1], HISTOGRAM_BINS + 1)
        edges = np.sign(grid) * np.expm1(np.abs(grid))
        edges[0], edges[-1] = low, high
        return np.unique(edges)
    return np.linspace(low, high, HISTOGRAM_BINS + 1)


def histogram(values: np.ndarray, edges: np.ndarray) -> list[float]:
    """Share of ``values`` per bin; values on the outer edges are included."""

    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return [0.0] * (len(edges) - 1)
    clipped = np.clip(finite, edges[0], edges[-1])
    counts, _ = np.histogram(clipped, bins=edges)
    return (counts / finite.size).astype(float).tolist()


def quantiles(values: np.ndarray) -> dict[str, float | None]:
    finite = values[np.isfinite(values)]
    levels = {"p01": 0.01, "p05": 0.05, "p25": 0.25, "p50": 0.5, "p75": 0.75, "p95": 0.95, "p99": 0.99}
    if finite.size == 0:
        return {key: None for key in levels} | {"min": None, "max": None}
    result = {key: float(np.quantile(finite, level)) for key, level in levels.items()}
    result["min"] = float(finite.min())
    result["max"] = float(finite.max())
    return result


class Reference:
    def __init__(self, preprocessor: Any, checkpoint_path: Path, split: dict[str, Any] | None = None):
        self.preprocessor = preprocessor
        self.schema = preprocessor.schema
        self.source = "quantile_grid"
        self.path: str | None = None
        self.rows = 0
        self.frame: pd.DataFrame | None = None
        self._numeric_cache: dict[str, np.ndarray] = {}
        self._edges_cache: dict[str, np.ndarray] = {}
        for candidate in self._candidates(Path(checkpoint_path), split or {}):
            frame = self._load(candidate)
            if frame is not None:
                self.frame, self.source, self.path, self.rows = frame, "holdout", str(candidate), len(frame)
                break

    @staticmethod
    def _candidates(checkpoint_path: Path, split: dict[str, Any]) -> list[Path]:
        paths = [checkpoint_path.parent / "holdout.csv"]
        recorded = split.get("holdout_csv")
        if recorded:
            paths.append(Path(str(recorded)))
        return paths

    def _load(self, path: Path) -> pd.DataFrame | None:
        try:
            if not path.is_file():
                return None
            frame = pd.read_csv(path, low_memory=False)
        except Exception:
            return None
        if not set(self.schema.column_names) <= set(frame.columns) or frame.empty:
            return None
        return frame.loc[:, self.schema.column_names]

    def describe(self) -> dict[str, Any]:
        note = (
            "Real held-out rows written by the training run."
            if self.source == "holdout"
            else "No holdout.csv found: discrete shares are exact training frequencies; "
            "numeric profiles are approximated from the fitted quantile grid."
        )
        return {"source": self.source, "path": self.path, "rows": self.rows, "note": note}

    # ------------------------------------------------------------------ numeric
    def numeric_values(self, name: str) -> np.ndarray:
        """Observed numeric reference values (non-null)."""

        if name in self._numeric_cache:
            return self._numeric_cache[name]
        if self.frame is not None:
            values = pd.to_numeric(self.frame[name], errors="coerce").to_numpy(dtype=np.float64)
            values = values[np.isfinite(values)]
        else:
            from tabjepa_studio.schema_view import numeric_decode

            grid = (np.arange(GRID_POINTS) + 0.5) / GRID_POINTS
            values = numeric_decode(self.preprocessor, name, grid * 2.0 - 1.0)
        self._numeric_cache[name] = values
        return values

    def edges(self, name: str) -> np.ndarray:
        if name not in self._edges_cache:
            from tabjepa_studio.schema_view import numeric_domain

            domain = numeric_domain(self.preprocessor, name)
            self._edges_cache[name] = histogram_edges(
                self.preprocessor, name, domain["min"], domain["max"]
            )
        return self._edges_cache[name]

    def missing_rate(self, name: str) -> float | None:
        if self.frame is None:
            return None
        return float(self.frame[name].isna().mean())

    def numeric_profile(self, name: str) -> dict[str, Any]:
        values = self.numeric_values(name)
        edges = self.edges(name)
        return {
            "mean": float(values.mean()) if values.size else None,
            "std": float(values.std(ddof=0)) if values.size else None,
            "quantiles": quantiles(values),
            "missing_rate": self.missing_rate(name),
            "histogram": {"edges": edges.astype(float).tolist(), "shares": histogram(values, edges)},
        }

    def draw_between(
        self, name: str, low: float, high: float, count: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Draw ``count`` values from the reference marginal restricted to ``[low, high]``.

        Empirical draw from the holdout when it has support in the interval; otherwise
        inverse-CDF sampling through the fitted quantile grid, which always has support
        anywhere inside the training range. Output is rounded/clipped to the column's
        precision and to the interval.
        """

        from tabjepa_studio.schema_view import numeric_decode

        feature = self.schema.feature(name)
        decimals = feature.effective_decimal_places
        if self.frame is not None:
            values = self.numeric_values(name)
            inside = values[(values >= low) & (values <= high)]
            if inside.size:
                return self._finish(rng.choice(inside, size=count, replace=True), low, high, decimals)
        x_knots, q_knots = self.preprocessor.numeric_transform_knots(name)
        transform = str(feature.transform)

        def forward(value: float) -> float:
            if transform.startswith("log1p"):
                return float(np.sign(value) * np.log1p(abs(value)))
            return float(value)

        cdf = lambda value: float(np.interp(forward(value), x_knots, (q_knots + 1.0) / 2.0))  # noqa: E731
        # Widen by half a precision step so an integer interval [30, 30] still has mass.
        half = 0.0 if decimals is None else 0.5 * 10.0 ** (-decimals)
        lo_p, hi_p = cdf(low - half), cdf(high + half)
        if hi_p <= lo_p:
            lo_p, hi_p = max(0.0, lo_p - 1e-6), min(1.0, hi_p + 1e-6)
        draws = rng.uniform(lo_p, hi_p, size=count)
        values = numeric_decode(self.preprocessor, name, draws * 2.0 - 1.0)
        return self._finish(values, low, high, decimals)

    @staticmethod
    def _finish(values: np.ndarray, low: float, high: float, decimals: int | None) -> np.ndarray:
        result = np.clip(np.asarray(values, dtype=np.float64), low, high)
        if decimals is None:
            return result
        # Snap onto the column's precision grid *inside* the closed interval: the
        # smallest representable value >= low and the largest <= high.
        factor = 10.0 ** decimals
        first = np.ceil(low * factor - 1e-9) / factor
        last = np.floor(high * factor + 1e-9) / factor
        return np.clip(np.round(result, decimals), first, last)

    # ----------------------------------------------------------------- discrete
    def discrete_shares(self, name: str) -> dict[str, float]:
        vocabulary = list(self.preprocessor.categories(name))
        if self.frame is None:
            return {
                value: float(share)
                for value, share in zip(vocabulary, self.preprocessor.category_frequencies(name), strict=True)
            }
        from tabjepa_studio.vocab import resolve_discrete

        series = self.frame[name]
        total = float(series.notna().sum())
        if total == 0:
            return {value: 0.0 for value in vocabulary}
        resolved, _unknown = resolve_discrete(self.preprocessor, name, series)
        counts = resolved.dropna().value_counts()
        return {value: float(counts.get(value, 0)) / total for value in vocabulary}

    def discrete_profile(self, name: str) -> dict[str, Any]:
        return {"shares": self.discrete_shares(name), "missing_rate": self.missing_rate(name)}
