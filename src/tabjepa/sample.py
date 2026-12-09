"""Generate unconditional or partial-column conditional synthetic rows."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from tabjepa import console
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
    parser.add_argument(
        "-q", "--quiet", action="store_true",
        help="Print only the final summary, no progress bar",
    )
    args = parser.parse_args()
    if args.rows is not None and args.rows <= 0:
        raise ValueError("--rows must be positive")
    if args.max_rejection_attempts < 0:
        raise ValueError("--max-rejection-attempts must be nonnegative")
    started = time.monotonic()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    console.header("TabJEPA-Flow generation", checkpoint_path.name)
    if not args.quiet:
        console.note(f"loading {checkpoint_path} ...")
    model, preprocessor, config = load_checkpoint(checkpoint_path, device)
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
    if isinstance(conditions, dict):
        conditioned_columns = list(conditions)
        requested_rows = args.rows if args.rows is not None else 100
    elif conditions is not None:
        conditioned_columns = list(conditions.columns)
        requested_rows = args.rows if args.rows is not None else len(conditions)
    else:
        conditioned_columns = []
        requested_rows = args.rows if args.rows is not None else 100
    output_path = Path(args.output).expanduser().resolve()
    dot = console.glyph("dot")
    solver = getattr(model.flow, "solver", "euler")
    passes = 1 + rounds
    if not args.quiet:
        console.fields([
            ("dataset", (f"{preprocessor.schema.name} {dot} "
                        f"{len(preprocessor.schema.features)} columns")),
            ("rows", f"{requested_rows:,}"),
            ("conditions", ", ".join(map(str, conditioned_columns)) or "none (unconditional)"),
            ("sampler", (f"{steps} {solver} flow steps x {passes} pass"
                        f"{'es' if passes != 1 else ''} "
                        f"({rounds} refinement round{'s' if rounds != 1 else ''})")),
            ("device", device),
            ("seed", args.seed),
            ("output", output_path),
        ])
        console.blank()
    generation_started = time.monotonic()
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
        progress=not args.quiet,
    )
    generation_seconds = time.monotonic() - generation_started
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    repairs = {name: count for name, count in report.repairs.items() if count}
    rate = len(frame) / generation_seconds if generation_seconds > 0 else float("inf")
    console.header("Generation complete", console.duration(time.monotonic() - started))
    console.fields([
        ("generated", (f"{len(frame):,} rows in {console.duration(generation_seconds)} "
                      f"({rate:,.0f} rows/s)")),
        ("redraws", (f"{report.rejection_attempts} "
                    "(extra draws for rows violating a hard constraint)")),
        ("repairs", console.mapping(repairs)),
        ("output", console.paint(str(output_path), "bold")),
    ])


if __name__ == "__main__":
    main()
