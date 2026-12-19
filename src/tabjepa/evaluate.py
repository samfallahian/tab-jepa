"""Evaluate a generated or imputed CSV against real reference data."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from tabjepa import console
from tabjepa.checkpoint import CURRENT_FORMAT, source_sha256, verified_indices, verified_source
from tabjepa.config import run_input_path
from tabjepa.data.csv_loader import load_csv_dataset
from tabjepa.data.dates import date_csv_dtypes
from tabjepa.data.metadata import CsvOptions, DatasetMetadata, load_metadata
from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.evaluation import _match_keys, _normalize_frame, evaluate_data, zero_rate_mae

# Row-level overlap below this is duplicate records, not leakage. Real datasets repeat
# themselves: 47 of Adult's 32,561 rows share their exact values with another row
# (0.14%), so a perfectly clean 3,256-row holdout still collides with the training
# split on about 5 rows (0.15%). A reference that is actually the training split
# collides on 100%, and the full source CSV on ~80%, so the two cases are nowhere near
# each other.
OVERLAP_TOLERANCE = 0.01


def main(argv: list[str] | None = None) -> None:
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
    parser.add_argument("--output", help="Defaults to <generated>.eval.json")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--checkpoint",
        help=(
            "Checkpoint whose recorded split validates --real. Defaults to "
            "checkpoint.pt beside the reference file when one exists."
        ),
    )
    parser.add_argument(
        "--source-csv",
        help="Original source for a moved checkpoint. Requires its exact test split.",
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
        default=20,
        help=(
            "Repeat the linear distinguishability test on this many draws of candidate "
            "rows and report the mean, spread and first draw "
            "(default 20, use 1 for a single draw)"
        ),
    )
    args = parser.parse_args(argv)
    if args.detection_repeats < 1:
        parser.error("--detection-repeats must be at least 1")

    started = time.monotonic()
    console.header("TabJEPA evaluation", Path(args.generated).name)
    metadata = load_metadata(args.metadata)
    date_dtypes = date_csv_dtypes(metadata.schema)
    real = read_modeled_csv(args.real, metadata)
    train, reference = _guard_reference(
        real,
        Path(args.real).expanduser().resolve(),
        args.checkpoint,
        allow_overlap=args.allow_training_overlap,
        options=metadata.csv,
        date_dtypes=date_dtypes,
        metadata=metadata,
        source_csv=args.source_csv,
    )
    candidate = Path(args.generated).expanduser().resolve()
    sidecar = candidate.with_suffix(".generation.json")
    generation = json.loads(sidecar.read_text()) if sidecar.is_file() else None
    if generation:
        if generation["csv_sha256"] != source_sha256(candidate):
            raise ValueError("Generated CSV differs from its generation report")
        if (
            reference.get("checkpoint_sha256")
            and generation["provenance"]["checkpoint_sha256"] != reference["checkpoint_sha256"]
        ):
            raise ValueError("Generation checkpoint differs from the evaluation checkpoint")
    generated = read_modeled_csv(args.generated, metadata)
    incomplete = read_modeled_csv(args.incomplete, metadata) if args.incomplete else None
    console.fields(
        [
            ("real", f"{Path(args.real).expanduser().resolve()}  ({len(real):,} rows)"),
            (
                "candidate",
                f"{Path(args.generated).expanduser().resolve()}  ({len(generated):,} rows)",
            ),
            (
                "incomplete",
                Path(args.incomplete).expanduser().resolve() if args.incomplete else None,
            ),
        ]
    )
    console.note("computing fidelity, association, detection and utility metrics...")
    report = evaluate_data(
        real,
        generated,
        metadata.schema,
        target=args.target,
        train=train,
        incomplete=incomplete,
        seed=args.seed,
        max_detection_rows=args.max_detection_rows,
        detection_repeats=args.detection_repeats,
    )
    report.overview["reference"] = reference
    report.overview["evaluation_seed"] = args.seed
    if generation:
        report.overview["sampler"] = generation["method"]
        report.overview["generation"] = generation
    if reference["status"] != "checkpoint_test":
        report.warnings.append(f"Reference status: {reference['status']}")
    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else candidate.with_suffix(".eval.json")
    )
    if output_path in {
        candidate,
        sidecar,
        *[
            Path(f).expanduser().resolve()
            for f in (
                args.real,
                args.checkpoint,
                args.metadata,
                args.incomplete,
                args.source_csv,
                reference.get("source_csv"),
                reference.get("checkpoint"),
            )
            if f
        ],
    }:
        parser.error("Report must be separate from all inputs")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    aggregate = report.aggregate
    utility = report.utility or {}
    console.header("Evaluation complete", console.duration(time.monotonic() - started))
    console.fields(
        [
            (
                "overall",
                console.paint(
                    _format(
                        aggregate.get("overall_quality_resampled", aggregate.get("overall_quality"))
                    ),
                    "bold",
                ),
            ),
            ("univariate", _format(aggregate.get("univariate_fidelity"))),
            ("zero rate MAE", _format(zero_rate_mae(report.columns))),
            ("associations", _format(aggregate.get("association_fidelity"))),
            (
                "target association MAE",
                _format(report.associations.get("target", {}).get("mean_absolute_error")),
            ),
            (
                "detection",
                _format(
                    report.detection.get("resampled", {}).get(
                        "quality_score", aggregate.get("detection_quality")
                    )
                ),
            ),
            ("detection AUC", _detection_line(report.detection)),
            (
                "overall (one draw)",
                _format(aggregate.get("overall_quality"))
                if "overall_quality_resampled" in aggregate
                else None,
            ),
            ("retention", _format(report.associations["structured"]["retention"])),
            ("retention (adjusted)", _format(report.associations["bias_corrected"]["retention"])),
            ("boosted AUC", _format(report.detection.get("roc_auc_boosted"))),
            ("utility metric", utility.get("metric")),
            ("utility test rows", utility.get("test_rows")),
            ("real train", _format(utility.get("real_train_score"))),
            ("candidate train", _format(utility.get("candidate_train_score"))),
            ("utility (relative)", _format(utility.get("relative_score"))),
            ("constraint validity", _format(aggregate.get("constraint_validity"))),
            ("report", console.paint(str(output_path), "bold")),
        ]
    )
    for warning in report.warnings:
        console.warning(warning)


def _guard_reference(
    real: pd.DataFrame,
    real_path: Path,
    checkpoint: str | None,
    allow_overlap: bool,
    options: CsvOptions,
    date_dtypes: dict[str, str] | None = None,
    *,
    metadata: DatasetMetadata | None = None,
    source_csv: str | None = None,
) -> tuple[pd.DataFrame | None, dict]:
    """Reconstruct a trusted checkpoint's split without trusting a holdout filename."""
    path = (
        Path(checkpoint).expanduser().resolve()
        if checkpoint
        else real_path.parent / "checkpoint.pt"
    )
    if not path.is_file():
        if checkpoint or source_csv:
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        console.note("No checkpoint. The reference is unverified.")
        return None, {"status": "unverified"}
    payload = torch.load(path, map_location="cpu", weights_only=True)
    split = payload.get("split")
    if not split:
        if source_csv:
            raise ValueError("A checkpoint with a recorded split is required for --source-csv")
        console.note(f"{path} records no split. The reference is unverified.")
        return None, {"status": "unverified"}

    source_path = (
        Path(source_csv).expanduser()
        if source_csv
        else run_input_path(split.get("source_csv") or "", path.parent.parent)
    )
    if not source_path.is_file():
        raise FileNotFoundError(
            f"Cannot verify the checkpoint split. Pass --source-csv pointing to the original "
            f"source file ({source_path})."
        )
    if payload.get("format_version") == CURRENT_FORMAT:
        if metadata is None:
            raise ValueError("Metadata required for checkpoint verification")
        source, indices = verified_source(split, source_path, metadata)
        digest = split["source_sha256"]
    else:
        digest = source_sha256(source_path)
        if split.get("source_sha256", digest) != digest:
            raise ValueError("Source CSV fingerprint differs from the checkpoint")
        source = (
            load_csv_dataset(source_path, metadata)
            if metadata
            else _read_csv(str(source_path), options, date_dtypes)
        )
        indices = verified_indices(split, len(source))
    # Smoke and capped runs can leave unused source rows.
    train, validation, test = [source.iloc[i].reset_index(drop=True) for i in indices]
    verification = "sha256" if split.get("source_sha256") else "indices"
    if metadata is not None and "preprocessor" in payload:
        pre = TabularPreprocessor.from_state_dict(payload["preprocessor"])
        schema = metadata.schema

        # New validation-only checks may be applied to previously generated samples.
        def model_rules(schema):
            return [
                c for c in schema.constraints if c.enforcement == "repair" or c.severity == "hard"
            ]

        if (
            pre.schema.name != schema.name
            or pre.schema.features != schema.features
            or model_rules(pre.schema) != model_rules(schema)
        ):
            raise ValueError("Metadata does not match the checkpoint schema")
        if not split.get("source_sha256"):
            fitted = TabularPreprocessor(
                pre.schema, pre.quantile_knots, pre.tail_knots, pre.atom_runs
            ).fit(train)
            if fitted.to_state_dict() != pre.to_state_dict():
                raise ValueError("Source training rows do not reproduce checkpoint preprocessing")
            verification = "legacy_preprocessor"

    def normalized(frame):
        if metadata is not None:
            return _normalize_frame(frame, metadata.schema, "reference")
        return frame.reset_index(drop=True)

    reference = normalized(real)
    info = {
        "checkpoint": str(path),
        "checkpoint_sha256": source_sha256(path),
        "source_sha256": digest,
        "source_csv": str(source_path.resolve()),
        "verification": verification,
        "split_seed": split.get("seed"),
        "status": "checkpoint_test",
    }
    try:
        pd.testing.assert_frame_equal(
            reference,
            normalized(test),
            check_dtype=False,
            check_exact=False,
            rtol=1e-14,
            atol=1e-14,
        )
    except AssertionError:
        # External references are allowed, but a substituted holdout or a reference
        # containing training or model-selection rows must never silently pass.
        info["status"] = "external"
        known_paths = {path.with_name("holdout.csv")}
        if split.get("holdout_csv"):
            known_paths.add(Path(split["holdout_csv"]).expanduser().resolve())
        seen = pd.concat([normalized(train), normalized(validation)], ignore_index=True)
        rate = float(_match_keys(reference).isin(_match_keys(seen)).mean())
        if real_path in known_paths or rate > OVERLAP_TOLERANCE or source_csv:
            message = (
                f"--real differs from the saved test split ({rate:.1%} match training or "
                f"validation). Check the source and use {path.with_name('holdout.csv')}."
            )
            if not allow_overlap:
                raise SystemExit(f"error: {message}")
            info["status"] = "overlap_override"
            console.warning(message)
    return train, info


def read_modeled_csv(path: str, metadata: DatasetMetadata) -> pd.DataFrame:
    """Training and sampling write comma-separated, headered modeled columns.

    Accept external files in the input dialect as well. Source-only options
    (e.g. skiprows and a custom decimal separator) must not distort our outputs.
    """
    options = metadata.csv
    dates = date_csv_dtypes(metadata.schema)
    standard = CsvOptions(
        keep_default_na=options.keep_default_na,
        null_values=tuple(set(options.null_values) | {""}),
        strip_whitespace=options.strip_whitespace,
    )
    try:
        frame = _read_csv(path, standard, dates)
        if set(metadata.schema.column_names) <= set(frame.columns):
            return frame
    except (UnicodeDecodeError, pd.errors.ParserError):
        pass
    return _read_csv(path, options, dates, names=metadata.schema.column_names)


def _read_csv(
    path: str,
    options: CsvOptions,
    date_dtypes: dict[str, str] | None = None,
    *,
    names: list[str] | None = None,
) -> pd.DataFrame:
    """Use the metadata's physical CSV conventions without rejecting bad candidates."""

    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    frame = pd.read_csv(
        csv_path,
        sep=options.delimiter,
        encoding=options.encoding,
        header=0 if options.header else None,
        names=None if options.header else names,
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
    """Show the same AUC used for the displayed overall score first."""

    auc = detection.get("roc_auc")
    if auc is None:
        return None
    line = f"{float(auc):.4f}"
    resampled = detection.get("resampled")
    if isinstance(resampled, dict):
        return (
            f"{resampled['roc_auc_mean']:.4f}  (sd {resampled['roc_auc_sd']:.4f} "
            f"over {resampled['repeats']} draws, first {line})"
        )
    return line


def _format(value: object) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


if __name__ == "__main__":
    main()
