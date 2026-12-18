"""Complete partial CSV rows using private training donors."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tabjepa.data.dates import date_csv_dtypes
from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.sample import export, guard_paths, matching_arguments, prepare
from tabjepa.synthesis import complete_rows, impute


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    matching_arguments(parser)
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--source-id-column",
        help="Column of original zero-based source positions to exclude from donor draws",
    )
    parser.add_argument(
        "--na-value",
        action="append",
        default=[],
        help="Additional input token to interpret as null; may be repeated",
    )
    parser.add_argument(
        "--completions-per-row",
        type=int,
        default=1,
        help="Independent joint completions for each input row; default: 1",
    )
    parser.add_argument(
        "--uncertainty-output",
        help="Optional CSV path for per-cell completion uncertainty",
    )
    parser.add_argument(
        "--observed-null-columns",
        default="",
        help=(
            "Comma-separated nullable columns whose nulls are real values to condition "
            "on rather than cells to fill (e.g. occupation, whose missing_semantics is "
            "not_collected)"
        ),
    )
    args = parser.parse_args(argv)
    if args.completions_per_row < 1:
        parser.error("--completions-per-row must be positive")
    matcher, checkpoint, output = prepare(args, "imputed.csv")
    uncertainty = (
        Path(args.uncertainty_output).expanduser().resolve() if args.uncertainty_output else None
    )
    guard_paths(matcher, checkpoint, output, inputs=[args.input], extras=[uncertainty])
    incomplete = pd.read_csv(
        args.input, na_values=args.na_value, dtype=date_csv_dtypes(matcher.schema)
    )
    ids = None
    if args.source_id_column:
        if (
            args.source_id_column in matcher.schema.column_names
            or args.source_id_column not in incomplete
        ):
            parser.error("Source ID column must be a separate input column")
        ids = incomplete.pop(args.source_id_column)
        if not pd.api.types.is_integer_dtype(ids) or (ids < 0).any():
            parser.error("Source IDs must be nonnegative integer positions")
    targets = _target_mask(matcher.preprocessor, incomplete, args.observed_null_columns)
    options = {"targets": targets, "seed": args.seed, "source_ids": ids}
    if args.completions_per_row == 1 and not uncertainty:
        frame, report = impute(matcher, incomplete, **options)
        export(frame, report, output)
    else:
        result = complete_rows(
            matcher, incomplete, completions_per_row=args.completions_per_row, **options
        )
        export(result.samples, result.report, output, index=True)
        if uncertainty:
            uncertainty.parent.mkdir(parents=True, exist_ok=True)
            result.uncertainty.to_csv(uncertainty, index=False)


def _target_mask(
    preprocessor: TabularPreprocessor,
    incomplete: pd.DataFrame,
    observed_null_columns: str,
) -> pd.DataFrame | None:
    """Nulls are targets except in the columns the caller declared as observed."""

    names = [name.strip() for name in observed_null_columns.split(",") if name.strip()]
    if not names:
        return None
    schema = preprocessor.schema
    unknown = sorted(set(names) - set(schema.column_names))
    if unknown:
        raise ValueError(f"--observed-null-columns names unknown columns: {unknown}")
    not_nullable = [name for name in names if not schema.feature(name).nullable]
    if not_nullable:
        raise ValueError(
            f"--observed-null-columns must name nullable columns; these are not: {not_nullable}"
        )
    targets = incomplete.isna()
    for name in names:
        if name in targets.columns:
            targets[name] = False
    return targets


if __name__ == "__main__":
    main()
