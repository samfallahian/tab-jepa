"""Impute null cells in a CSV using a TabJEPA-Flow checkpoint."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from tabjepa import console
from tabjepa.checkpoint import load_checkpoint
from tabjepa.data.dates import date_csv_dtypes
from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.device import configure_matmul_precision, resolve_device, seed_everything
from tabjepa.synthesis import complete_rows, impute


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="Incomplete input CSV")
    parser.add_argument("--output", default="outputs/imputed.csv")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--flow-steps", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-rejection-attempts", type=int, default=10)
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
    parser.add_argument(
        "-q", "--quiet", action="store_true",
        help="Print only the final summary, no progress bar",
    )
    args = parser.parse_args()
    if args.completions_per_row <= 0:
        raise ValueError("--completions-per-row must be positive")
    if args.max_rejection_attempts < 0:
        raise ValueError("--max-rejection-attempts must be nonnegative")
    started = time.monotonic()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    console.header("TabJEPA-Flow imputation", checkpoint_path.name)
    if not args.quiet:
        console.note(f"loading {checkpoint_path} ...")
    model, preprocessor, config = load_checkpoint(checkpoint_path, device)
    # Inherit the precision the checkpoint was trained under, so generation matches
    # training unless the caller overrides it in the config.
    configure_matmul_precision(config.get("float32_matmul_precision"))
    steps = args.flow_steps if args.flow_steps is not None else int(config["sampling"]["flow_steps"])
    # One generator for both code paths below, so --uncertainty-output no longer
    # changes the imputed values at a fixed seed.
    generator = torch.Generator().manual_seed(args.seed)
    input_path = Path(args.input).expanduser().resolve()
    incomplete = pd.read_csv(
        input_path, na_values=args.na_value, dtype=date_csv_dtypes(preprocessor.schema)
    )
    omitted_columns = set(preprocessor.schema.column_names) - set(incomplete.columns)
    targets = _target_mask(preprocessor, incomplete, args.observed_null_columns)
    requested = (
        int(incomplete.isna().sum().sum()) if targets is None else int(targets.to_numpy().sum())
    )
    missing_cells = requested + len(incomplete) * len(omitted_columns)
    output_path = Path(args.output).expanduser().resolve()
    dot = console.glyph("dot")
    if not args.quiet:
        cells = len(incomplete) * len(preprocessor.schema.column_names)
        share = missing_cells / cells if cells else 0.0
        console.fields([
            ("input", f"{input_path}  ({len(incomplete):,} rows)"),
            ("to impute", f"{missing_cells:,} cells ({share:.1%} of the table)"
                          + (f" {dot} {len(omitted_columns)} omitted column"
                             f"{'s' if len(omitted_columns) != 1 else ''}"
                             if omitted_columns else "")),
            ("completions", f"{args.completions_per_row} per row"),
            ("sampler", f"{steps} {getattr(model.flow, 'solver', 'euler')} flow steps"),
            ("device", device),
            ("seed", args.seed),
            ("output", output_path),
        ])
        console.blank()
    imputation_started = time.monotonic()
    if args.completions_per_row == 1 and args.uncertainty_output is None:
        frame, report = impute(
            model,
            preprocessor,
            incomplete,
            flow_steps=steps,
            targets=targets,
            device=device,
            max_rejection_attempts=args.max_rejection_attempts,
            generator=generator,
            progress=not args.quiet,
        )
        uncertainty = None
    else:
        result = complete_rows(
            model,
            preprocessor,
            incomplete,
            flow_steps=steps,
            completions_per_row=args.completions_per_row,
            targets=targets,
            device=device,
            max_rejection_attempts=args.max_rejection_attempts,
            generator=generator,
            progress=not args.quiet,
        )
        frame, report = result.samples, result.report
        uncertainty = result.uncertainty
    imputation_seconds = time.monotonic() - imputation_started
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # The uncertainty CSV joins on ``source_row``, so the index has to be written
    # whenever it exists -- not only when there is more than one completion per row.
    write_index = args.completions_per_row > 1 or args.uncertainty_output is not None
    frame.to_csv(output_path, index=write_index)
    uncertainty_path = None
    if args.uncertainty_output is not None:
        uncertainty_path = Path(args.uncertainty_output).expanduser().resolve()
        uncertainty_path.parent.mkdir(parents=True, exist_ok=True)
        assert uncertainty is not None
        uncertainty.to_csv(uncertainty_path, index=False)
    remaining_missing = int(frame.isna().sum().sum())
    repairs = {name: count for name, count in report.repairs.items() if count}
    console.header("Imputation complete", console.duration(time.monotonic() - started))
    console.fields([
        ("imputed", (f"{missing_cells:,} cells in {len(incomplete):,} rows "
                    f"in {console.duration(imputation_seconds)}")),
        ("output rows", f"{len(frame):,} ({args.completions_per_row} per input row)"),
        ("null cells", f"{remaining_missing:,} in the output"),
        ("redraws", (f"{report.rejection_attempts} "
                    "(extra draws for rows violating a hard constraint)")),
        ("repairs", console.mapping(repairs)),
        ("output", console.paint(str(output_path), "bold")),
        ("uncertainty", uncertainty_path),
    ])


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
            "--observed-null-columns must name nullable columns; "
            f"these are not: {not_nullable}"
        )
    targets = incomplete.isna()
    for name in names:
        if name in targets.columns:
            targets[name] = False
    return targets


if __name__ == "__main__":
    main()
