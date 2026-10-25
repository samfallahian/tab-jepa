"""Summary statistics for a generated or imputed table, side by side with the reference.

Per column the summary carries the output's own statistics, the reference statistics on
the *same* histogram bins / category list, and one similarity number in ``[0, 1]``:

* numeric:  ``1 - KS``, the two-sample Kolmogorov-Smirnov distance to the reference;
* discrete: ``1 - TVD``, one minus the total-variation distance between category shares.

These are marginal, per-column checks meant as a quick sanity read in the GUI, not a
replacement for ``tabjepa-evaluate`` (which scores associations, detection, utility and
privacy). A conditioned column is expected to differ from the reference -- that is the
point of conditioning -- so it is flagged and excluded from the overall average.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from tabjepa_studio.reference import Reference, histogram, quantiles

TOP_CATEGORIES = 20


def ks_distance(left: np.ndarray, right: np.ndarray) -> float | None:
    left = np.sort(left[np.isfinite(left)])
    right = np.sort(right[np.isfinite(right)])
    if left.size == 0 or right.size == 0:
        return None
    grid = np.concatenate([left, right])
    cdf_left = np.searchsorted(left, grid, side="right") / left.size
    cdf_right = np.searchsorted(right, grid, side="right") / right.size
    return float(np.max(np.abs(cdf_left - cdf_right)))


def _numeric_block(values: np.ndarray, edges: np.ndarray) -> dict[str, Any]:
    finite = values[np.isfinite(values)]
    return {
        "mean": float(finite.mean()) if finite.size else None,
        "std": float(finite.std(ddof=0)) if finite.size else None,
        "quantiles": quantiles(finite),
        "histogram": {"edges": edges.astype(float).tolist(), "shares": histogram(finite, edges)},
    }


def column_summary(
    series: pd.Series,
    feature: Any,
    preprocessor: Any,
    reference: Reference,
) -> dict[str, Any]:
    missing = series.isna()
    count = int(len(series))
    summary: dict[str, Any] = {
        "name": feature.name,
        "kind": feature.kind.value,
        "family": "numeric" if feature.is_numeric else "discrete",
        "count": count,
        "missing": int(missing.sum()),
        "missing_rate": float(missing.mean()) if count else 0.0,
        "distinct": int(series.nunique(dropna=True)),
    }
    if count == 0:
        summary["similarity"] = None
        return summary
    if feature.is_numeric:
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
        edges = reference.edges(feature.name)
        summary.update(_numeric_block(values, edges))
        ref_values = reference.numeric_values(feature.name)
        ref = reference.numeric_profile(feature.name)
        summary["reference"] = {
            "mean": ref["mean"],
            "std": ref["std"],
            "quantiles": ref["quantiles"],
            "missing_rate": ref["missing_rate"],
            "shares": ref["histogram"]["shares"],
        }
        distance = ks_distance(values, ref_values)
        summary["similarity"] = None if distance is None else 1.0 - distance
        summary["std_ratio"] = (
            summary["std"] / ref["std"] if summary.get("std") is not None and ref["std"] else None
        )
    else:
        from tabjepa_studio.vocab import resolve_discrete

        vocabulary = list(preprocessor.categories(feature.name))
        resolved, _unknown = resolve_discrete(preprocessor, feature.name, series)
        # Anything outside the vocabulary (never produced by the model) keeps its spelling.
        observed = resolved.where(resolved.notna(), series.astype("string")).dropna().astype(str)
        total = float(len(observed)) or 1.0
        counts = observed.value_counts()
        shares = {value: float(counts.get(value, 0)) / total for value in vocabulary}
        reference_shares = reference.discrete_shares(feature.name)
        ordered = sorted(
            vocabulary,
            key=lambda value: -(shares.get(value, 0.0) + reference_shares.get(value, 0.0)),
        )
        top = ordered[:TOP_CATEGORIES]
        summary["categories"] = [
            {
                "value": value,
                "count": int(counts.get(value, 0)),
                "share": shares.get(value, 0.0),
                "reference_share": reference_shares.get(value, 0.0),
            }
            for value in top
        ]
        rest = ordered[TOP_CATEGORIES:]
        summary["other"] = {
            "categories": len(rest),
            "share": float(sum(shares.get(value, 0.0) for value in rest)),
            "reference_share": float(sum(reference_shares.get(value, 0.0) for value in rest)),
        }
        summary["reference"] = {"missing_rate": reference.missing_rate(feature.name)}
        if len(observed):
            tvd = 0.5 * sum(abs(shares.get(v, 0.0) - reference_shares.get(v, 0.0)) for v in vocabulary)
            summary["similarity"] = float(1.0 - tvd)
        else:
            summary["similarity"] = None
    return summary


def summarize(
    frame: pd.DataFrame,
    preprocessor: Any,
    reference: Reference,
    *,
    conditioned: set[str] | None = None,
    target_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Whole-table summary; with ``target_mask`` also a summary of generated cells only."""

    schema = preprocessor.schema
    conditioned = conditioned or set()
    columns = []
    imputed_columns = []
    for position, feature in enumerate(schema.features):
        if feature.name not in frame.columns:
            continue
        block = column_summary(frame[feature.name], feature, preprocessor, reference)
        block["conditioned"] = feature.name in conditioned
        if target_mask is not None:
            mask = target_mask[:, position]
            block["imputed"] = int(mask.sum())
            if mask.any():
                only = column_summary(
                    frame[feature.name].reset_index(drop=True)[mask], feature, preprocessor, reference
                )
                only["imputed"] = int(mask.sum())
                imputed_columns.append(only)
        columns.append(block)
    scored = [item["similarity"] for item in columns if item.get("similarity") is not None and not item["conditioned"]]
    modeled = frame.loc[:, [name for name in schema.column_names if name in frame.columns]]
    overview: dict[str, Any] = {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "modeled_columns": int(len(modeled.columns)),
        "missing_cells": int(modeled.isna().sum().sum()),
        "duplicate_rows": int(modeled.duplicated().sum()) if len(modeled) else 0,
        "mean_similarity": float(np.mean(scored)) if scored else None,
        "reference": reference.describe(),
    }
    if target_mask is not None:
        overview["imputed_cells"] = int(target_mask.sum())
        overview["rows_with_imputations"] = int(target_mask.any(axis=1).sum())
        filled = np.zeros_like(target_mask)
        for position, name in enumerate(schema.column_names):
            if name in frame.columns:
                filled[:, position] = target_mask[:, position] & frame[name].reset_index(drop=True).isna().to_numpy()
        # A generated cell may legitimately stay null (nullable column, structural
        # missingness); count them so a user is not surprised by blanks.
        overview["imputed_as_missing"] = int(filled.sum())
    return {"overview": overview, "columns": columns, "imputed_columns": imputed_columns or None}
