"""Read and pre-flight an uploaded CSV against a checkpoint's schema.

``tabjepa.synthesis.encode_imputation`` rejects a whole request on the first bad cell.
For a GUI that is a poor experience -- the user uploads 50,000 rows and learns about one
typo at a time. This module finds *every* problem up front, reports it per column, and
(optionally) turns invalid observed cells into imputation targets instead of errors.

It replicates the library's rules rather than inventing new ones:

* unknown categories and non-numeric / out-of-bound numerics are fatal in the library;
* numbers with more decimals than the column's output precision are fatal in the
  library -- here they are rounded to that precision (reported as a warning), which is
  exactly the normalisation the model applies to its own outputs;
* observed numerics outside the *training* range are accepted by the library but
  clamped by the encoder, and the imputed file then contains the clamped value -- this
  is reported as a warning so it is never silent;
* observed cells that contradict a declared constraint are fatal in the library.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from tabjepa_studio.schema_view import numeric_domain
from tabjepa_studio.vocab import apply_declared_missing, canonical_series, resolve_discrete

EXAMPLES = 6


def read_csv_upload(data: bytes, na_values: list[str] | None = None) -> pd.DataFrame:
    """Parse exactly like ``tabjepa-impute``: pandas defaults plus extra null tokens."""

    if not data:
        raise ValueError("the uploaded file is empty")
    try:
        # pandas silently renames a repeated header to ``name.1``; read the raw header
        # row first so duplicates are reported instead of becoming unknown columns.
        header = pd.read_csv(io.BytesIO(data), header=None, nrows=1, dtype=str, keep_default_na=False)
        names = [str(item).strip() for item in header.iloc[0].tolist()] if len(header) else []
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"duplicate column names in the header: {repeated}")
        frame = pd.read_csv(io.BytesIO(data), na_values=list(na_values or []), low_memory=False)
    except ValueError as error:
        if str(error).startswith("duplicate column names"):
            raise
        raise ValueError(f"could not parse CSV: {error}") from error
    except Exception as error:
        raise ValueError(f"could not parse CSV: {error}") from error
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


@dataclass
class PreparedImputation:
    report: dict[str, Any]
    frame: pd.DataFrame  # modeled columns only, invalid cells already blanked if requested
    targets: pd.DataFrame | None  # None -> every null is a target (library default)
    target_mask: np.ndarray  # rows x schema columns, True where a value will be generated
    passthrough: pd.DataFrame  # extra columns, re-attached to the output untouched
    column_order: list[str]  # output column order (original upload order + omitted schema columns)


def comparable(preprocessor: Any, name: str, series: pd.Series) -> pd.Series:
    """Canonical keys of a column, resolving discrete cells to their vocabulary spelling first."""

    feature = preprocessor.schema.feature(name)
    if feature.is_discrete:
        resolved, _unknown = resolve_discrete(preprocessor, name, series)
        return canonical_series(resolved.where(resolved.notna(), series))
    return canonical_series(series)


def constraint_conflicts(preprocessor: Any, frame: pd.DataFrame) -> list[tuple[Any, str, np.ndarray]]:
    """Rows where *supplied* cells contradict a declared constraint.

    Same rules as ``tabjepa.synthesis._validate_observed_constraints``: a
    ``derived_mapping`` conflict needs both cells observed; a ``conditional_missing``
    conflict is a trigger value in the source with a value in the target. Returns
    ``(constraint, dependent column, row mask)`` for every constraint that fires.
    """

    from tabjepa.canonical import canonical_key, values_equal

    found: list[tuple[Any, str, np.ndarray]] = []
    for constraint in preprocessor.schema.constraints:
        params = constraint.parameters
        if constraint.kind == "derived_mapping":
            source, target = str(params["source"]), str(params["target"])
            if source not in frame or target not in frame:
                continue
            lookup = {canonical_key(key): value for key, value in params["mapping"].items()}
            expected = comparable(preprocessor, source, frame[source]).map(lambda key: lookup.get(key))
            expected = expected.where(expected.notna(), None)
            conflict = (
                frame[source].notna() & frame[target].notna() & expected.notna()
                & ~values_equal(expected, frame[target])
            )
        elif constraint.kind == "conditional_missing":
            source, target = str(params["if"]["column"]), str(params["target"])
            if source not in frame or target not in frame:
                continue
            trigger = canonical_key(params["if"]["equals"])
            conflict = comparable(preprocessor, source, frame[source]).eq(trigger) & frame[target].notna()
        else:
            continue
        mask = conflict.to_numpy(dtype=bool)
        if mask.any():
            found.append((constraint, target, mask))
    return found


def _examples(series: pd.Series) -> list[str]:
    return series.astype(str).value_counts().index[:EXAMPLES].tolist()


def prepare_imputation(
    preprocessor: Any,
    upload: pd.DataFrame,
    *,
    observed_null_columns: list[str] | None = None,
    invalid_policy: str = "error",
    extra_columns: str = "keep",
) -> PreparedImputation:
    if invalid_policy not in ("error", "impute"):
        raise ValueError("invalid_policy must be 'error' or 'impute'")
    if extra_columns not in ("keep", "drop"):
        raise ValueError("extra_columns must be 'keep' or 'drop'")
    schema = preprocessor.schema
    errors: list[str] = []
    warnings: list[str] = []
    if upload.empty or len(upload.columns) == 0:
        raise ValueError("the CSV has no rows or no columns")
    duplicated = upload.columns[upload.columns.duplicated()].tolist()
    if duplicated:
        raise ValueError(f"duplicate column names: {duplicated}")

    modeled = [name for name in upload.columns if name in schema.column_names]
    extra = [name for name in upload.columns if name not in schema.column_names]
    omitted = [name for name in schema.column_names if name not in upload.columns]
    if not modeled:
        raise ValueError(
            "none of the CSV columns belong to the model schema; expected some of: "
            + ", ".join(schema.column_names)
        )
    frame = upload.loc[:, modeled].reset_index(drop=True).copy()
    declared = apply_declared_missing(schema, frame)
    for name, count in declared.items():
        warnings.append(
            f"{name}: {count} cell(s) match the column's declared missing-value tokens "
            f"({', '.join(map(str, schema.feature(name).missing_values))}) and are treated as blank"
        )
    blank = pd.DataFrame(False, index=frame.index, columns=modeled)
    columns: list[dict[str, Any]] = []

    for name in modeled:
        feature = schema.feature(name)
        series = frame[name]
        missing = series.isna()
        info: dict[str, Any] = {
            "name": name,
            "status": "modeled",
            "kind": feature.kind.value,
            "nullable": bool(feature.nullable),
            "nulls": int(missing.sum()),
            "invalid": 0,
            "invalid_examples": [],
            "clamped": 0,
            "rounded": 0,
        }
        observed = series[~missing]
        bad = pd.Series(False, index=series.index)
        if feature.is_numeric:
            domain = numeric_domain(preprocessor, name)
            numeric = pd.to_numeric(observed, errors="coerce")
            non_numeric = numeric.isna()
            bad.loc[non_numeric[non_numeric].index] = True
            valid = numeric[~non_numeric].astype(float)
            below = valid < feature.lower - 1e-9 if feature.lower is not None else valid < -np.inf
            above = valid > feature.upper + 1e-9 if feature.upper is not None else valid > np.inf
            bad.loc[valid[below | above].index] = True
            decimals = feature.effective_decimal_places
            kept = valid[~(below | above)]
            if decimals is not None and len(kept):
                rounded = kept.round(decimals)
                changed = ~np.isclose(kept.to_numpy(), rounded.to_numpy(), rtol=0, atol=1e-9)
                info["rounded"] = int(changed.sum())
                kept = rounded
            if len(kept):
                frame.loc[kept.index, name] = kept.astype("int64") if decimals == 0 else kept
            outside = kept[(kept < domain["min"] - 1e-9) | (kept > domain["max"] + 1e-9)]
            info["clamped"] = int(len(outside))
            if info["rounded"]:
                warnings.append(f"{name}: {info['rounded']} value(s) rounded to {decimals} decimal place(s)")
            if info["clamped"]:
                warnings.append(
                    f"{name}: {info['clamped']} observed value(s) lie outside the training range "
                    f"[{domain['min']:g}, {domain['max']:g}]; the model's encoder clamps them and "
                    "the output will contain the clamped value"
                )
        else:
            _resolved, unknown = resolve_discrete(preprocessor, name, series)
            bad.loc[series.index[unknown]] = True
        info["invalid"] = int(bad.sum())
        if info["invalid"]:
            info["invalid_examples"] = _examples(series[bad])
            message = (
                f"{name}: {info['invalid']} invalid value(s) "
                f"(e.g. {', '.join(info['invalid_examples'][:3])})"
            )
            (warnings if invalid_policy == "impute" else errors).append(
                message + (" -> will be imputed" if invalid_policy == "impute" else "")
            )
            blank[name] = bad.to_numpy()
        columns.append(info)

    if invalid_policy == "impute":
        for name in modeled:
            if blank[name].any():
                frame[name] = frame[name].astype(object).where(~blank[name], None)

    # Declared-constraint contradictions among observed cells (library: fatal).
    for constraint, target, conflict in constraint_conflicts(preprocessor, frame):
        count = int(conflict.sum())
        rows = (np.flatnonzero(conflict)[:5] + 1).tolist()
        message = f"{count} row(s) violate constraint {constraint.name!r} (e.g. data rows {rows})"
        if invalid_policy == "impute":
            frame[target] = frame[target].astype(object).where(~conflict, None)
            blank[target] = blank[target].to_numpy() | conflict
            warnings.append(message + f" -> {target} will be regenerated")
        else:
            errors.append(message)

    observed_nulls = [name.strip() for name in (observed_null_columns or []) if name and name.strip()]
    for name in observed_nulls:
        if name not in schema.column_names:
            errors.append(f"observed-null column {name!r} is not in the schema")
        elif not schema.feature(name).nullable:
            errors.append(f"observed-null column {name!r} is not nullable")
        elif name not in modeled:
            errors.append(f"observed-null column {name!r} is not in the CSV")

    targets: pd.DataFrame | None = None
    target_frame = frame.isna()
    if observed_nulls:
        targets = target_frame.copy()
        for name in observed_nulls:
            if name in targets.columns:
                # Nulls the user supplied are context ("genuinely absent"); cells this
                # module blanked because they were invalid are still requests to fill.
                targets[name] = blank[name].to_numpy(dtype=bool)
        target_frame = targets
    full_mask = np.ones((len(frame), len(schema.column_names)), dtype=bool)
    for position, name in enumerate(schema.column_names):
        if name in target_frame.columns:
            full_mask[:, position] = target_frame[name].to_numpy(dtype=bool)

    by_name = {item["name"]: item for item in columns}
    for position, name in enumerate(schema.column_names):
        if name in by_name:
            by_name[name]["targets"] = int(full_mask[:, position].sum())
    if omitted:
        warnings.append(
            f"{len(omitted)} schema column(s) are absent and will be generated for every row: "
            + ", ".join(omitted)
        )
    if extra:
        warnings.append(
            f"{len(extra)} column(s) are not in the schema and will be "
            + ("passed through unchanged" if extra_columns == "keep" else "dropped")
            + ": " + ", ".join(extra)
        )
    target_cells = int(full_mask.sum())
    if target_cells == 0:
        errors.append("there is nothing to impute: no null cells in modeled columns and no omitted columns")

    report = {
        "rows": int(len(frame)),
        "columns": columns,
        "omitted": omitted,
        "extra": [{"name": name, "status": "extra", "nulls": int(upload[name].isna().sum())} for name in extra],
        "nullable_columns": [name for name in modeled if schema.feature(name).nullable],
        "target_cells": target_cells,
        "rows_with_targets": int(full_mask.any(axis=1).sum()),
        "errors": errors,
        "warnings": warnings,
        "can_run": not errors,
    }
    passthrough = upload.loc[:, extra].reset_index(drop=True) if extra_columns == "keep" else upload.iloc[:, :0]
    order = [name for name in upload.columns if name in schema.column_names or extra_columns == "keep"]
    order += omitted
    return PreparedImputation(report, frame, targets, full_mask, passthrough, order)
