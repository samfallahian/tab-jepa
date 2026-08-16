"""Evaluate a generated or imputed CSV against real reference data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from tabjepa.data.metadata import CsvOptions, load_metadata
from tabjepa.evaluation import evaluate_data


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
        "--max-detection-rows",
        type=int,
        default=20_000,
        help="Maximum combined rows used by the distinguishability test",
    )
    args = parser.parse_args()

    metadata = load_metadata(args.metadata)
    real = _read_csv(args.real, metadata.csv)
    generated = _read_csv(args.generated, metadata.csv)
    incomplete = _read_csv(args.incomplete, metadata.csv) if args.incomplete else None
    report = evaluate_data(
        real,
        generated,
        metadata.schema,
        target=args.target,
        incomplete=incomplete,
        seed=args.seed,
        max_detection_rows=args.max_detection_rows,
    )
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    aggregate = report.aggregate
    utility = report.utility or {}
    print(
        f"real_rows={len(real):,} candidate_rows={len(generated):,} "
        f"overall_quality={_format(aggregate.get('overall_quality'))} "
        f"univariate={_format(aggregate.get('univariate_fidelity'))} "
        f"associations={_format(aggregate.get('association_fidelity'))} "
        f"detection={_format(aggregate.get('detection_quality'))} "
        f"utility_relative={_format(utility.get('relative_score'))} "
        f"constraint_validity={_format(aggregate.get('constraint_validity'))} "
        f"output={output_path}"
    )


def _read_csv(path: str, options: CsvOptions) -> pd.DataFrame:
    """Use the metadata's physical CSV conventions without rejecting bad candidates."""

    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    frame = pd.read_csv(
        csv_path,
        sep=options.delimiter,
        encoding=options.encoding,
        header=0 if options.header else None,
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


def _format(value: object) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


if __name__ == "__main__":
    main()
