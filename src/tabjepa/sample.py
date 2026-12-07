"""Generate unconditional or partial-column conditional synthetic rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from tabjepa.checkpoint import load_checkpoint
from tabjepa.data.dates import date_csv_dtypes
from tabjepa.device import configure_matmul_precision, resolve_device, seed_everything
from tabjepa.synthesis import synthesize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--rows",
        type=int,
        help="Rows to generate (default: 100; inferred from --conditions-csv)",
    )
    parser.add_argument("--output", default="outputs/synthetic.csv")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--flow-steps", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-rejection-attempts", type=int, default=10)
    parser.add_argument(
        "--refinement-rounds",
        type=int,
        help=(
            "Re-decode the generated cells in this many passes, each conditioned on the "
            "values the others produced. Targets cross-column structure; costs one extra "
            "flow integration per pass. Defaults to sampling.refinement_rounds."
        ),
    )
    condition_group = parser.add_mutually_exclusive_group()
    condition_group.add_argument(
        "--conditions",
        help='JSON object broadcast to every row, e.g. \'{"income": ">50K"}\'',
    )
    condition_group.add_argument(
        "--conditions-csv",
        help="Partial CSV with one condition row per output row",
    )
    args = parser.parse_args()
    if args.rows is not None and args.rows <= 0:
        raise ValueError("--rows must be positive")
    if args.max_rejection_attempts < 0:
        raise ValueError("--max-rejection-attempts must be nonnegative")
    seed_everything(args.seed)
    device = resolve_device(args.device)
    model, preprocessor, config = load_checkpoint(args.checkpoint, device)
    # Inherit the precision the checkpoint was trained under, so generation matches
    # training unless the caller overrides it in the config.
    configure_matmul_precision(config.get("float32_matmul_precision"))
    # ``or`` treated an explicit 0 as "unset" and silently substituted the config
    # value, hiding an input error instead of letting sample_conditional reject it.
    steps = args.flow_steps if args.flow_steps is not None else int(config["sampling"]["flow_steps"])
    # A dedicated CPU generator: sampling is then reproducible from --seed alone, on
    # every backend, without depending on process-global RNG state.
    generator = torch.Generator().manual_seed(args.seed)
    rounds = (
        args.refinement_rounds
        if args.refinement_rounds is not None
        else int(config["sampling"].get("refinement_rounds", 0))
    )
    if rounds < 0:
        raise ValueError("--refinement-rounds must be nonnegative")
    conditions = None
    if args.conditions is not None:
        conditions = json.loads(args.conditions)
        if not isinstance(conditions, dict):
            raise ValueError("--conditions must decode to a JSON object")
    elif args.conditions_csv is not None:
        conditions = pd.read_csv(
            Path(args.conditions_csv).expanduser().resolve(), dtype=date_csv_dtypes(preprocessor.schema)
        )
    frame, report = synthesize(
        model,
        preprocessor,
        flow_steps=steps,
        conditions=conditions,
        rows=args.rows,
        device=device,
        max_rejection_attempts=args.max_rejection_attempts,
        generator=generator,
        refinement_rounds=rounds,
    )
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    if isinstance(conditions, dict):
        conditioned_columns = list(conditions)
    elif conditions is not None:
        conditioned_columns = list(conditions.columns)
    else:
        conditioned_columns = []
    repairs = {name: count for name, count in report.repairs.items() if count}
    print(
        f"generated={len(frame):,} conditioned_columns={conditioned_columns} "
        f"device={device} flow_steps={steps} refinement_rounds={rounds} output={output_path} "
        f"constraint_repairs={repairs} "
        f"rejection_attempts={report.rejection_attempts}"
    )


if __name__ == "__main__":
    main()
