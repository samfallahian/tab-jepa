"""Evaluate a generated or imputed CSV against real reference data."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from tabjepa import console
from tabjepa.checkpoint import load_split
from tabjepa.data.dates import date_csv_dtypes
from tabjepa.data.metadata import CsvOptions, load_metadata
from tabjepa.evaluation import evaluate_data

# Row-level overlap below this is duplicate records, not leakage. Real datasets repeat
# themselves: 47 of Adult's 32,561 rows share their exact values with another row
# (0.14%), so a perfectly clean 3,256-row holdout still collides with the training
# split on about 5 rows (0.15%). A reference that is actually the training split
# collides on 100%, and the full source CSV on ~80%, so the two cases are nowhere near
# each other.
OVERLAP_TOLERANCE = 0.01


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", required=True, help="Real reference CSV")
    parser.add_argument(
        "--generated",
        required=True,
        help="Synthetic or completed/imputed CSV to evaluate",
    )
    parser.add_argument(
        "--metadata",
        "--metadata-path",
        dest="metadata",
        required=True,
        help="Dataset metadata YAML",
    )
    parser.add_argument(
        "--incomplete",
        help=(
            "Optional original incomplete CSV. Its null cells define imputed cells; all inputs "
            "must be row-aligned."
        ),
    )
    parser.add_argument(
        "--target",
        help="Target for train-on-generated/test-on-real utility (defaults to metadata target)",
    )
    parser.add_argument("--output", default="outputs/evaluation.json")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--checkpoint",
        help=(
            "Checkpoint whose recorded split validates --real. Defaults to "
            "checkpoint.pt beside the reference file when one exists."
        ),
    )
    parser.add_argument(
        "--allow-training-overlap",
        action="store_true",
        help="Evaluate anyway when --real is found to contain training rows",
    )
    parser.add_argument(
        "--max-detection-rows",
        type=int,
        default=20_000,
        help="Maximum combined rows used by the distinguishability test",
    )
    parser.add_argument(
        "--detection-repeats",
        type=int,
        default=1,
        help=(
            "Repeat the linear distinguishability test on this many draws of candidate "
            "rows and report the mean and spread beside the single-draw headline "
            "(default 1: headline only)"
        ),
    )
    args = parser.parse_args()
    if args.detection_repeats < 1:
        parser.error("--detection-repeats must be at least 1")

    started = time.monotonic()
    console.header("TabJEPA-Flow evaluation", Path(args.generated).name)
    metadata = load_metadata(args.metadata)
    date_dtypes = date_csv_dtypes(metadata.schema)
    real = _read_csv(args.real, metadata.csv, date_dtypes)
    _guard_reference(
        real,
        Path(args.real).expanduser().resolve(),
        args.checkpoint,
        allow_overlap=args.allow_training_overlap,
        options=metadata.csv,
        date_dtypes=date_dtypes,
    )
    generated = _read_csv(args.generated, metadata.csv, date_dtypes)
    incomplete = _read_csv(args.incomplete, metadata.csv, date_dtypes) if args.incomplete else None
    console.fields([
        ("real", f"{Path(args.real).expanduser().resolve()}  ({len(real):,} rows)"),
        ("candidate", f"{Path(args.generated).expanduser().resolve()}  ({len(generated):,} rows)"),
        ("incomplete", Path(args.incomplete).expanduser().resolve() if args.incomplete else None),
    ])
    console.note("computing fidelity, association, detection and utility metrics...")
    report = evaluate_data(
        real,
        generated,
        metadata.schema,
        target=args.target,
        incomplete=incomplete,
        seed=args.seed,
        max_detection_rows=args.max_detection_rows,
        detection_repeats=args.detection_repeats,
    )
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    aggregate = report.aggregate
    utility = report.utility or {}
    console.header("Evaluation complete", console.duration(time.monotonic() - started))
    console.fields([
        ("overall quality", console.paint(_format(aggregate.get("overall_quality")), "bold")),
        ("univariate", _format(aggregate.get("univariate_fidelity"))),
        ("associations", _format(aggregate.get("association_fidelity"))),
        ("detection", _format(aggregate.get("detection_quality"))),
        ("detection AUC", _detection_line(report.detection)),
        ("overall (mean AUC)", _format(aggregate.get("overall_quality_resampled"))
                               if "overall_quality_resampled" in aggregate else None),
        ("utility (relative)", _format(utility.get("relative_score"))),
        ("constraint validity", _format(aggregate.get("constraint_validity"))),
        ("report", console.paint(str(output_path), "bold")),
    ])
    console.note("scores are in [0, 1], higher is better; details are in the JSON report")


def _guard_reference(
    real: pd.DataFrame,
    real_path: Path,
    checkpoint: str | None,
    allow_overlap: bool,
    options: CsvOptions,
    date_dtypes: dict[str, str] | None = None,
) -> None:
    """Refuse a reference file that provably contains rows the model trained on.

    This is the failure the 2026-08-16 review found first and the one that is hardest
    to notice afterwards: `README.md` said to evaluate against the full source CSV,
    90% of which was training data, and every fidelity number in the report was
    inflated with nothing in the output hinting at it. Nothing structural stopped a
    repeat, so the check is now on by default and fails closed.

    The evidence comes from the split recorded in the checkpoint. When the source CSV
    it names is still on disk the check is exact: the training rows are reconstructed
    from their indices and matched against the reference. Otherwise it falls back to
    row counts, which still catch the two mistakes people actually make -- passing the
    whole source CSV, or passing the training split.

    Deliberately *not* flagged: a reference file whose rows are simply absent from the
    holdout. Evaluating against an unrelated real dataset is a legitimate thing to do,
    and treating "not the holdout" as "overlaps training" would block it.
    """

    checkpoint_path = Path(checkpoint).expanduser().resolve() if checkpoint else None
    if checkpoint_path is None:
        candidate = real_path.parent / "checkpoint.pt"
        checkpoint_path = candidate if candidate.is_file() else None
    if checkpoint_path is None:
        console.note(
            "--real was not verified against a training split. Pass --checkpoint "
            "to confirm the reference file is unseen data."
        )
        return
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    split = load_split(checkpoint_path)
    if split is None:
        console.note(f"{checkpoint_path} records no split; --real could not be verified.")
        return

    holdout_csv = split.get("holdout_csv")
    if holdout_csv and Path(holdout_csv).expanduser().resolve() == real_path:
        return
    problems: list[str] = []
    train_indices = list(split.get("train_indices") or ())
    train_rows = len(train_indices)
    total_rows = int(split.get("source_rows") or 0) or sum(
        len(split.get(key) or ())
        for key in ("train_indices", "validation_indices", "test_indices")
    )
    if len(real) == total_rows and total_rows:
        problems.append(
            f"{real_path.name} has {len(real):,} rows, the size of the full source "
            f"dataset; {train_rows:,} of those rows are training data"
        )
    elif len(real) == train_rows and train_rows:
        problems.append(f"{real_path.name} is the size of the training split ({train_rows:,} rows)")

    source_csv = split.get("source_csv")
    if source_csv and Path(source_csv).is_file() and train_indices:
        source = _read_csv(str(source_csv), options, date_dtypes)
        shared = [column for column in real.columns if column in source.columns]
        if shared and max(train_indices) < len(source):
            trained = set(_row_keys(source.iloc[train_indices][shared]))
            overlap = sum(1 for row in _row_keys(real[shared]) if row in trained)
            rate = overlap / max(1, len(real))
            if rate > OVERLAP_TOLERANCE:
                problems.append(
                    f"{overlap:,} of {len(real):,} reference rows ({rate:.1%}) appear in "
                    f"the training split of {Path(source_csv).name}"
                )
    elif not problems:
        console.note(
            f"{Path(source_csv).name if source_csv else 'the source CSV'} is no longer "
            "on disk, so --real was checked by row count only."
        )
    if not problems:
        return
    message = (
        "--real overlaps data the model was trained on: "
        + "; ".join(problems)
        + f". Evaluate against {holdout_csv or 'the holdout written by training'} instead, "
        "or pass --allow-training-overlap to proceed knowing the metrics are inflated."
    )
    if not allow_overlap:
        raise SystemExit(f"error: {message}")
    console.warning(message)


def _row_keys(frame: pd.DataFrame) -> list[tuple[str, ...]]:
    """Hashable, dtype-insensitive row keys for membership tests."""

    return list(map(tuple, frame.astype("string").fillna("").to_numpy()))


def _read_csv(path: str, options: CsvOptions, date_dtypes: dict[str, str] | None = None) -> pd.DataFrame:
    """Use the metadata's physical CSV conventions without rejecting bad candidates."""

    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    frame = pd.read_csv(
        csv_path,
        sep=options.delimiter,
        encoding=options.encoding,
        header=0 if options.header else None,
        dtype=date_dtypes,
        quotechar=options.quotechar,
        escapechar=options.escapechar,
        comment=options.comment,
        skiprows=options.skiprows,
        skipinitialspace=options.skipinitialspace,
        na_values=list(options.null_values),
        keep_default_na=options.keep_default_na,
        decimal=options.decimal,
        thousands=options.thousands,
        on_bad_lines="error",
    )
    frame.columns = [str(column).strip() for column in frame.columns]
    if options.strip_whitespace:
        for column in frame.select_dtypes(include=["object", "string"]).columns:
            frame[column] = frame[column].astype("string").str.strip()
    return frame


def _detection_line(detection: dict) -> str | None:
    """The single-draw AUC, and the mean and spread of the repeated draws if any."""

    auc = detection.get("roc_auc")
    if auc is None:
        return None
    line = f"{float(auc):.4f}"
    resampled = detection.get("resampled")
    if isinstance(resampled, dict):
        line += (f"  (mean {resampled['roc_auc_mean']:.4f}, sd {resampled['roc_auc_sd']:.4f} "
                 f"over {resampled['repeats']} draws)")
    return line


def _format(value: object) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


if __name__ == "__main__":
    main()
