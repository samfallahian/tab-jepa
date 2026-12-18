"""Dtype-insensitive value comparison shared across the pipeline.

Every value in a heterogeneous table arrives spelled however pandas happened to
type the column it came from, and that typing is not stable: a single null
upcasts an ``int64`` column to ``float64``, so the very same category reads as
``"13"`` in one frame and ``"13.0"`` in the next. Comparing with ``astype(str)``
therefore silently fails whenever the two sides were parsed from differently
shaped inputs.

This module holds the one canonical answer to "are these the same value", so the
preprocessor's vocabulary lookup, the constraint engine, and the loader's
category validation all agree. It deliberately depends on nothing inside the
package: ``constraints`` imports ``data.preprocessing``, so the shared helper
cannot live in either without creating a cycle.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["canonical_key", "values_equal"]


def canonical_key(value: object) -> str:
    """A comparison key under which ``13``, ``13.0`` and ``"13"`` are the same value.

    Every ``derived_mapping`` comparison used to go through ``astype(str)`` on both
    sides, which is only safe when both sides already have the same dtype -- and they
    do not. ``Series.map`` with an integer-valued mapping returns ``int64`` only when
    every source value maps; one NA or one unmapped category upcasts the result to
    ``float64``, and ``astype(str)`` then yields ``"13.0"`` against an ``Int64``
    column's ``"13"``. Every row reads as mismatched, which is reachable with the
    shipped ``metadata/adult.yaml``: one blank ``education-num`` cell in a conditions
    CSV was enough to reject the whole request.

    Text is stripped but never case-folded: ``"no"`` and ``"No"`` stay distinct
    categories, because collapsing them would merge vocabulary entries that a
    dataset may legitimately separate.
    """

    if isinstance(value, (bool, np.bool_)):
        return str(value)
    if isinstance(value, (int, float, np.integer, np.floating)) and pd.notna(value):
        return str(int(value)) if float(value).is_integer() else repr(float(value))
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, str):
        text = value.strip()
        if "_" in text:
            return text
        try:
            number = float(text)
        except ValueError:
            return text
    else:
        number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.notna(number):
        as_float = float(number)
        return str(int(as_float)) if as_float.is_integer() else repr(as_float)
    if pd.isna(value):
        return ""
    return str(value).strip()


def values_equal(left: pd.Series, right: pd.Series) -> pd.Series:
    """Element-wise equality that compares numerics as numbers and text as text.

    Missing on both sides counts as equal, missing on one side as unequal, so this is
    usable directly as a mismatch predicate.
    """

    left_numeric = pd.to_numeric(left, errors="coerce")
    right_numeric = pd.to_numeric(right, errors="coerce")
    both_numeric = left_numeric.notna() & right_numeric.notna()
    numeric_equal = both_numeric & np.isclose(
        left_numeric.fillna(0.0).astype(float),
        right_numeric.fillna(0.0).astype(float),
        rtol=0.0,
        atol=1e-9,
    )
    left_text = left.map(canonical_key)
    right_text = right.map(canonical_key)
    text_equal = ~both_numeric & (left_text == right_text) & (left.isna() == right.isna())
    return numeric_equal | text_equal
