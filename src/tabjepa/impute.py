"""Impute null cells in a CSV using a TabJEPA-Flow checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tabjepa.checkpoint import load_checkpoint
from tabjepa.device import resolve_device, seed_everything
from tabjepa.synthesis import impute


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="Incomplete input CSV")
    parser.add_argument("--output", default="outputs/imputed.csv")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--flow-steps", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--na-value",
        action="append",
        default=[],
        help="Additional input token to interpret as null; may be repeated",
    )
    args = parser.parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    model, preprocessor, config = load_checkpoint(args.checkpoint, device)
    steps = args.flow_steps or int(config["sampling"]["flow_steps"])
    input_path = Path(args.input).expanduser().resolve()
    incomplete = pd.read_csv(input_path, na_values=args.na_value)
    missing_cells = int(incomplete.isna().sum().sum())
    frame, report = impute(
        model,
        preprocessor,
        incomplete,
        flow_steps=steps,
        device=device,
    )
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    remaining_missing = int(frame.isna().sum().sum())
    print(
        f"rows={len(frame):,} requested_imputations={missing_cells:,} "
        f"remaining_missing={remaining_missing:,} device={device} flow_steps={steps} "
        f"output={output_path} constraint_repairs={report.violations_before_repair}"
    )


if __name__ == "__main__":
    main()
