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
from tabjepa.config import run_input_path
from tabjepa.data.dates import date_csv_dtypes
from tabjepa.data.metadata import load_metadata
from tabjepa.device import configure_matmul_precision, resolve_device, seed_everything
from tabjepa.evaluate import _guard_reference, read_modeled_csv
from tabjepa.evaluate import main as evaluate_main
from tabjepa.matching import PredictiveMatcher, matching_blocks
from tabjepa.synthesis import synthesize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--rows",
        type=int,
        help="Rows to generate (default: 100; inferred from --conditions-csv)",
    )
    parser.add_argument(
        "--sampler",
        choices=("flow", "matching"),
        default="flow",
        help="Matching uses private training data for unconditional generation",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Score the generated CSV against the checkpoint holdout",
    )
    parser.add_argument("--evaluation-output", help="JSON path (default <output>.eval.json)")
    parser.add_argument("--source-csv", help="Original CSV for matching or evaluation")
    parser.add_argument("--metadata", help="Metadata for matching or evaluation")
    parser.add_argument("--detection-repeats", type=int, default=20)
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
        "-q",
        "--quiet",
        action="store_true",
        help="Print only the final summary, no progress bar",
    )
    args = parser.parse_args()
    matching = args.sampler == "matching"
    if args.evaluation_output:
        args.evaluate = True
    if (args.evaluate or matching) and (args.conditions is not None or args.conditions_csv):
        parser.error("Matching and automatic holdout evaluation require unconditional samples")
    if matching and (args.flow_steps is not None or args.refinement_rounds is not None):
        parser.error("Flow steps and refinement rounds apply only to the flow sampler")
    if args.detection_repeats < 1:
        parser.error("--detection-repeats must be positive")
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
    steps = (
        args.flow_steps if args.flow_steps is not None else int(config["sampling"]["flow_steps"])
    )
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
            Path(args.conditions_csv).expanduser().resolve(),
            dtype=date_csv_dtypes(preprocessor.schema),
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
    holdout = checkpoint_path.with_name("holdout.csv")
    protected = {checkpoint_path, holdout}
    if matching or args.evaluate:
        data = config["data"]
        run = checkpoint_path.parent.parent.parent
        metadata_path = (
            Path(args.metadata).expanduser().resolve()
            if args.metadata
            else run_input_path(data["metadata_path"], run)
        )
        source = (
            Path(args.source_csv).expanduser().resolve()
            if args.source_csv
            else run_input_path(data["csv_path"], run)
        )
        protected.update((source, metadata_path))
        for path in (metadata_path, source, holdout):
            if not path.is_file():
                parser.error(
                    f"Missing input {path}. Check --source-csv, --metadata and holdout.csv"
                )
    if args.evaluate:
        evaluation = (
            Path(args.evaluation_output).expanduser().resolve()
            if args.evaluation_output
            else output_path.with_suffix(".eval.json")
        )
        if evaluation in protected or evaluation == output_path:
            parser.error("Evaluation JSON must be separate from the inputs and sample CSV")
    if output_path in protected:
        parser.error("Sample CSV would overwrite an input")
    dot = console.glyph("dot")
    solver = getattr(model.flow, "solver", "euler")
    passes = 1 + rounds
    if not args.quiet:
        console.fields(
            [
                (
                    "dataset",
                    (
                        f"{preprocessor.schema.name} {dot} "
                        f"{len(preprocessor.schema.features)} columns"
                    ),
                ),
                ("rows", f"{requested_rows:,}"),
                ("conditions", ", ".join(map(str, conditioned_columns)) or "none (unconditional)"),
                (
                    "sampler",
                    "predictive matching"
                    if matching
                    else (
                        f"{steps} {solver} flow steps x {passes} pass"
                        f"{'es' if passes != 1 else ''} "
                        f"({rounds} refinement round{'s' if rounds != 1 else ''})"
                    ),
                ),
                ("device", device),
                ("seed", args.seed),
                ("output", output_path),
            ]
        )
        console.blank()
    generation_started = time.monotonic()
    if matching:
        console.warning("Matching uses private training records. Keep the output private.")
        metadata = load_metadata(metadata_path)
        train, _ = _guard_reference(
            read_modeled_csv(str(holdout), metadata),
            holdout,
            str(checkpoint_path),
            False,
            metadata.csv,
            metadata=metadata,
            source_csv=str(source),
        )
        matcher = PredictiveMatcher(
            model.jepa,
            preprocessor,
            train,
            matching_blocks(metadata.schema),
        )
        frame, rejected = matcher.sample_screened(
            requested_rows, args.seed, args.max_rejection_attempts
        )
        details = [("rejected proposals", rejected)]
    else:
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
        repairs = {name: count for name, count in report.repairs.items() if count}
        details = [("redraws", report.rejection_attempts), ("repairs", console.mapping(repairs))]
    generation_seconds = time.monotonic() - generation_started
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    rate = len(frame) / generation_seconds if generation_seconds > 0 else float("inf")
    console.header("Generation complete", console.duration(time.monotonic() - started))
    console.fields(
        [
            (
                "generated",
                (
                    f"{len(frame):,} rows in {console.duration(generation_seconds)} "
                    f"({rate:,.0f} rows/s)"
                ),
            ),
            *details,
            ("output", console.paint(str(output_path), "bold")),
        ]
    )

    if args.evaluate:
        evaluate_main(
            [
                "--real",
                str(holdout),
                "--generated",
                str(output_path),
                "--metadata",
                str(metadata_path),
                "--source-csv",
                str(source),
                "--checkpoint",
                str(checkpoint_path),
                "--output",
                str(evaluation),
                "--seed",
                str(args.seed),
                "--detection-repeats",
                str(args.detection_repeats),
                "--sampler",
                args.sampler,
            ]
        )


if __name__ == "__main__":
    main()
