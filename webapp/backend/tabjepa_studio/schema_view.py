"""Describe a checkpoint's schema to the GUI -- entirely from the checkpoint itself.

Nothing here knows about any particular dataset. Every column's widget, domain, and
vocabulary is derived from the fitted ``TabularPreprocessor`` stored in the checkpoint:

* discrete columns (categorical / boolean / ordinal) expose the *fitted* vocabulary --
  the exact set the model can emit and accept -- with training-split frequencies;
* numeric columns (continuous / count) expose the training range, the declared bounds,
  and the output precision, which together define what a condition may contain;
* nullable columns may be conditioned on "missing"; non-nullable ones may not;
* declared constraints and registered derived mappings are passed through so the UI can
  keep conditions mutually consistent before the backend re-validates them.

A *reference* distribution (see :mod:`tabjepa_studio.reference`) supplies quantiles and
histograms so a user can see where the mass is before picking a value.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from tabjepa_studio.reference import Reference


def numeric_decode(preprocessor: Any, name: str, encoded: np.ndarray) -> np.ndarray:
    """Map encoded ``[-1, 1]`` values to domain values exactly as the model's output does."""

    feature = preprocessor.schema.feature(name)
    state = preprocessor._states[name]  # noqa: SLF001 - fitted state, read-only use
    return preprocessor._inverse_numeric(np.asarray(encoded, dtype=np.float64), state, feature)  # noqa: SLF001


def numeric_domain(preprocessor: Any, name: str) -> dict[str, Any]:
    """The values a numeric condition may take, and why.

    The encoder maps a raw value through the fitted quantile grid with ``np.interp``,
    which *clamps* anything outside the training range to the nearest end. A condition
    of ``age=120`` on a model trained up to 90 would therefore be encoded, conditioned
    on, and written back to the output as 90. The GUI refuses such values rather than
    let them be silently rewritten, so the allowed interval is the training range
    intersected with the declared bounds.
    """

    feature = preprocessor.schema.feature(name)
    low, high = (float(value) for value in numeric_decode(preprocessor, name, np.array([-1.0, 1.0])))
    if feature.lower is not None:
        low = max(low, float(feature.lower))
    if feature.upper is not None:
        high = min(high, float(feature.upper))
    decimals = feature.effective_decimal_places
    step = None if decimals is None else 10.0 ** (-decimals)
    return {
        "min": low,
        "max": high,
        "declared_lower": feature.lower,
        "declared_upper": feature.upper,
        "decimals": decimals,
        "step": step,
        "integer": decimals == 0,
    }


def _finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def describe_column(preprocessor: Any, feature: Any, reference: Reference) -> dict[str, Any]:
    derived = preprocessor.derived_columns()
    column: dict[str, Any] = {
        "name": feature.name,
        "kind": feature.kind.value,
        "role": feature.role.value,
        "nullable": bool(feature.nullable),
        "missing_semantics": feature.missing_semantics,
        "transform": feature.transform,
        "relationship_groups": list(feature.relationship_groups),
        "derived_from": derived.get(feature.name),
        "family": "numeric" if feature.is_numeric else "discrete",
    }
    if feature.is_numeric:
        column["numeric"] = numeric_domain(preprocessor, feature.name)
        column["reference"] = reference.numeric_profile(feature.name)
    else:
        categories = list(preprocessor.categories(feature.name))
        frequencies = list(preprocessor.category_frequencies(feature.name))
        column["categories"] = [
            {"value": value, "frequency": float(share)}
            for value, share in zip(categories, frequencies, strict=True)
        ]
        column["reference"] = reference.discrete_profile(feature.name)
    return column


def describe_schema(entry_summary: dict[str, Any], preprocessor: Any, reference: Reference) -> dict[str, Any]:
    schema = preprocessor.schema
    derived_state = preprocessor._derived  # noqa: SLF001
    return {
        **entry_summary,
        "dataset": schema.name,
        "metadata": {key: _finite(value) for key, value in (schema.metadata or {}).items()
                     if isinstance(value, (str, int, float, bool)) or value is None},
        "columns": [describe_column(preprocessor, feature, reference) for feature in schema.features],
        "constraints": [constraint.to_dict() for constraint in schema.constraints],
        "derived": {
            name: {"source": state.source, "mapping": {str(k): v for k, v in state.mapping.items()}}
            for name, state in derived_state.items()
        },
        "reference": reference.describe(),
    }
