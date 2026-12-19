"""Generate screened synthetic rows from a checkpoint and its private training donors."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from tabjepa.checkpoint import load_matcher, source_sha256
from tabjepa.data.dates import date_csv_dtypes
from tabjepa.evaluate import main as evaluate_main
from tabjepa.synthesis import synthesize


def matching_arguments(parser):
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-csv", help="Original CSV if relocated")
    parser.add_argument("--metadata", help="Original metadata if relocated")
    parser.add_argument("--output", help="CSV destination (defaults beside checkpoint)")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("-q", "--quiet", action="store_true")


def prepare(args, default):
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    output = (
        Path(args.output).expanduser().resolve() if args.output else checkpoint.with_name(default)
    )
    if not args.quiet:
        print("Loading private training donors. Keep generated files private.", flush=True)
    matcher = load_matcher(
        checkpoint, args.device, source_csv=args.source_csv, metadata=args.metadata
    )
    return matcher, checkpoint, output


def guard_paths(matcher, checkpoint, output, *, inputs=(), extras=()):
    protected = {
        checkpoint,
        checkpoint.with_name("holdout.csv"),
        matcher.source_path,
        matcher.metadata_path,
        checkpoint.with_name("config.yaml"),
        checkpoint.with_name("metrics.jsonl"),
    }
    protected.update(Path(f).expanduser().resolve() for f in inputs if f)
    paths = [output, output.with_suffix(".generation.json"), *extras]
    paths = [p.resolve() for p in paths if p]
    if len(set(paths)) != len(paths) or protected.intersection(paths):
        raise ValueError("Outputs must be distinct and must not overwrite an input")


def export(frame, report, output, *, index=False):
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=index)
    payload = asdict(report)
    payload["csv_sha256"] = source_sha256(output)
    output.with_suffix(".generation.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"Wrote {len(frame):,} rows to {output} ({report.rejected_hard} invalid proposals, "
        f"{report.rejected_copies} rejected copies, {report.training_matches} retained matches)"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    matching_arguments(parser)
    parser.add_argument(
        "--target-matching",
        choices=("auto", "vector", "logistic"),
        default="auto",
        help="Auto uses logistic scores for eligible final binary targets and vectors otherwise",
    )
    parser.add_argument("--rows", type=int, help="Default 100 or the number of CSV rows")
    parser.add_argument(
        "--evaluate", action="store_true", help="Score unconditional output against holdout.csv"
    )
    parser.add_argument("--evaluation-output")
    parser.add_argument("--detection-repeats", type=int, default=20)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--conditions", help="JSON object broadcast to all rows")
    group.add_argument(
        "--conditions-csv", help="One partial row per request. Blanks are fixed nulls."
    )
    args = parser.parse_args(argv)
    evaluate = args.evaluate or args.evaluation_output
    conditional = args.conditions is not None or args.conditions_csv is not None
    if evaluate and conditional:
        parser.error("Automatic holdout scoring requires unconditional samples")
    if conditional and args.target_matching == "logistic":
        parser.error("Logistic matching requires unconditional samples")
    if args.detection_repeats < 1 or (args.rows is not None and args.rows < 1):
        parser.error("Rows and detector repeats must be positive")
    matcher, checkpoint, output = prepare(
        args, "conditional.csv" if conditional else "synthetic.csv"
    )
    holdout = checkpoint.with_name("holdout.csv")
    evaluation = None
    if evaluate:
        if not holdout.is_file():
            parser.error(f"Missing test split {holdout}")
        evaluation = (
            Path(args.evaluation_output).expanduser().resolve()
            if args.evaluation_output
            else output.with_suffix(".eval.json")
        )
    guard_paths(matcher, checkpoint, output, inputs=[args.conditions_csv], extras=[evaluation])
    conditions = None
    if args.conditions is not None:
        conditions = json.loads(args.conditions)
        if not isinstance(conditions, dict):
            parser.error("--conditions must be a JSON object")
    elif args.conditions_csv:
        conditions = pd.read_csv(args.conditions_csv, dtype=date_csv_dtypes(matcher.schema))
    frame, report = synthesize(
        matcher,
        rows=args.rows,
        conditions=conditions,
        seed=args.seed,
        target_matching=args.target_matching,
    )
    export(frame, report, output)
    if evaluate:
        evaluate_main(
            [
                "--real",
                str(holdout),
                "--generated",
                str(output),
                "--metadata",
                str(matcher.metadata_path),
                "--source-csv",
                str(matcher.source_path),
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(evaluation),
                "--seed",
                str(args.seed),
                "--detection-repeats",
                str(args.detection_repeats),
            ]
        )


if __name__ == "__main__":
    main()
