"""Vectorised value resolution that matches the library's own lookups exactly.

Two rules from ``tabjepa`` are reproduced here rather than re-invented:

* A discrete cell resolves to a vocabulary entry by **exact spelling first**, then by
  ``canonical_key`` (``TabularPreprocessor._transform_discrete``). The order matters: a
  pandas ``bool`` column reads ``True``, whose string is ``"True"`` (in the vocabulary)
  but whose canonical key is ``"1"`` (not). Canonical-only matching rejects every
  boolean read from a CSV.
* A column's declared ``missing_values`` tokens mean null
  (``tabjepa.data.csv_loader.load_csv_dataset``, which compares stripped strings).

Both work on *distinct* values, so they cost O(unique values), not O(rows).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def resolve_discrete(preprocessor: Any, name: str, series: pd.Series) -> tuple[pd.Series, np.ndarray]:
    """Map a column onto its vocabulary spelling.

    Returns ``(resolved, unknown)``: ``resolved`` holds the vocabulary spelling of every
    recognised cell and ``<NA>`` elsewhere; ``unknown`` flags non-null cells the model
    would reject.
    """

    state = preprocessor._states[name]  # noqa: SLF001 - fitted state, read-only use
    encoded, unknown = preprocessor._transform_discrete(series.reset_index(drop=True), state)  # noqa: SLF001
    categories = np.asarray(state.categories, dtype=object)
    position = encoded.astype(np.int64) - preprocessor.CATEGORY_OFFSET
    valid = (position >= 0) & (position < len(categories))
    values = np.full(len(series), None, dtype=object)
    values[valid] = categories[position[valid]]
    resolved = pd.Series(values, index=series.index, dtype=object).where(pd.notna(values), pd.NA)
    missing = series.isna().to_numpy()
    return resolved, np.asarray(unknown, dtype=bool) & ~missing


def canonical_series(series: pd.Series) -> pd.Series:
    """``canonical_key`` of every cell, computed once per distinct value."""

    from tabjepa.canonical import canonical_key

    uniques = pd.unique(series.dropna())
    lookup = {value: canonical_key(value) for value in uniques}
    return series.map(lambda item: lookup.get(item, "") if pd.notna(item) else "")


def apply_declared_missing(schema: Any, frame: pd.DataFrame) -> dict[str, int]:
    """Blank cells that match a column's declared ``missing_values``; return counts.

    Matches the stripped spelling (as the training loader does) or the canonical key, so
    ``4`` and ``4.0`` both hit a declared ``"4"`` after pandas upcasts a column.
    """

    counts: dict[str, int] = {}
    for name in frame.columns:
        if name not in schema.column_names:
            continue
        tokens = schema.feature(name).missing_values
        if not tokens:
            continue
        from tabjepa.canonical import canonical_key

        spelled = {str(token).strip() for token in tokens}
        canonical = {canonical_key(token) for token in tokens}
        series = frame[name]
        text = series.astype("string").str.strip()
        hit = (text.isin(spelled) | canonical_series(series).isin(canonical)) & series.notna()
        hit = hit.to_numpy(dtype=bool)
        if hit.any():
            frame[name] = series.astype(object).where(~hit, None)
            counts[name] = int(hit.sum())
    return counts
