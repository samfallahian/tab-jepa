"""Impute null cells in a CSV using a TabJEPA-Flow checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tabjepa.checkpoint import load_checkpoint
from tabjepa.device import resolve_device, seed_everything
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
    args = parser.parse_args()
    if args.completions_per_row <= 0:
        raise ValueError("--completions-per-row must be positive")
    if args.max_rejection_attempts < 0:
        raise ValueError("--max-rejection-attempts must be nonnegative")
    seed_everything(args.seed)
    device = resolve_device(args.device)
    model, preprocessor, config = load_checkpoint(args.checkpoint, device)
    steps = args.flow_steps or int(config["sampling"]["flow_steps"])
    input_path = Path(args.input).expanduser().resolve()
    incomplete = pd.read_csv(input_path, na_values=args.na_value)
    omitted_columns = set(preprocessor.schema.column_names) - set(incomplete.columns)
    missing_cells = int(incomplete.isna().sum().sum()) + len(incomplete) * len(
        omitted_columns
    )
    if args.completions_per_row == 1 and args.uncertainty_output is None:
        frame, report = impute(
            model,
            preprocessor,
            incomplete,
            flow_steps=steps,
            device=device,
            max_rejection_attempts=args.max_rejection_attempts,
        )
        uncertainty = None
    else:
        result = complete_rows(
            model,
            preprocessor,
            incomplete,
            flow_steps=steps,
            completions_per_row=args.completions_per_row,
            device=device,
            max_rejection_attempts=args.max_rejection_attempts,
        )
        frame, report = result.samples, result.report
        uncertainty = result.uncertainty
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=args.completions_per_row > 1)
    uncertainty_path = None
    if args.uncertainty_output is not None:
        uncertainty_path = Path(args.uncertainty_output).expanduser().resolve()
        uncertainty_path.parent.mkdir(parents=True, exist_ok=True)
        assert uncertainty is not None
        uncertainty.to_csv(uncertainty_path, index=False)
    remaining_missing = int(frame.isna().sum().sum())
    repairs = {name: count for name, count in report.repairs.items() if count}
    print(
        f"input_rows={len(incomplete):,} output_rows={len(frame):,} "
        f"completions_per_row={args.completions_per_row} "
        f"requested_imputations={missing_cells:,} "
        f"remaining_missing={remaining_missing:,} device={device} flow_steps={steps} "
        f"output={output_path} uncertainty_output={uncertainty_path} "
        f"constraint_repairs={repairs} "
        f"rejection_attempts={report.rejection_attempts}"
    )


if __name__ == "__main__":
    main()
