"""Hide observed test targets and measure recovery and uncertainty over repeated draws."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from tabjepa import FeatureRole, complete_rows, load_matcher
from tabjepa.canonical import canonical_key
from tabjepa.data.dates import numeric_values
from tabjepa.data.metadata import load_metadata
from tabjepa.evaluate import _guard_reference, read_modeled_csv
from tabjepa.sample import export

ROOT = Path(__file__).resolve().parents[1]


def score(truth, uncertainty, feature):
    """Score only deliberately hidden, known values. Abstentions count separately."""
    u = uncertainty.set_index("source_row")
    y = truth.loc[u.index, feature.name]
    result = {
        "column": feature.name,
        "hidden": len(u),
        "missing_draw_rate": float(u.missing_rate.mean()),
    }
    available = u.missing_rate < 1
    result["scored"] = int(available.sum())
    if not available.any():
        return result
    u, y = u.loc[available], y.loc[available]
    if feature.is_numeric:
        actual = numeric_values(y, feature)
        result.update(
            mae=float((actual - u["mean"]).abs().mean()),
            coverage_90=float(actual.between(u.p05, u.p95).mean()),
            mean_width_90=float((u.p95 - u.p05).mean()),
        )
    else:
        probabilities = []
        brier = []
        for actual, dist in zip(y, u.probabilities):
            p = {canonical_key(k): v for k, v in json.loads(dist).items()}
            correct = p.get(canonical_key(actual), 0.0)
            probabilities.append(correct)
            brier.append(1 - 2 * correct + sum(v * v for v in p.values()))
        result.update(
            mode_accuracy=float((u["mode"].map(canonical_key) == y.map(canonical_key)).mean()),
            mean_true_probability=float(np.mean(probabilities)),
            brier=float(np.mean(brier)),
        )
    return result


def evaluate(directory, out, args):
    checkpoint = directory / "checkpoint.pt"
    matcher = load_matcher(checkpoint, args.device)
    metadata = load_metadata(matcher.metadata_path)
    holdout = directory / "holdout.csv"
    real = read_modeled_csv(str(holdout), metadata)
    _, reference = _guard_reference(
        real,
        holdout,
        str(checkpoint),
        False,
        metadata.csv,
        metadata=metadata,
        source_csv=str(matcher.source_path),
    )
    targets = [f for f in matcher.schema.features if f.role == FeatureRole.TARGET]
    if args.column:
        feature = matcher.schema.feature(args.column)
    elif len(targets) == 1:
        feature = targets[0]
    else:
        raise ValueError("Select a single column with --column")
    observed = real.dropna(subset=[feature.name])
    if observed.empty:
        raise ValueError(f"No observed values for {feature.name}")
    truth = observed.sample(min(args.max_rows, len(observed)), random_state=args.seed).sort_index()
    mask = pd.DataFrame(False, index=truth.index, columns=truth.columns)
    mask[feature.name] = True
    incomplete = truth.mask(mask)
    result = complete_rows(
        matcher, incomplete, targets=mask, completions_per_row=args.completions, seed=args.seed
    )
    metrics = score(truth, result.uncertainty, feature)
    print(directory.name, metrics, flush=True)
    metrics.update(seed=args.seed, completions=args.completions, reference=reference)
    out.mkdir(parents=True, exist_ok=False)
    for name, frame in [("truth", truth), ("incomplete", incomplete), ("mask", mask)]:
        frame.to_csv(out / f"{name}.csv", index_label="source_row")
    export(result.samples, result.report, out / "completions.csv", index=True)
    result.uncertainty.to_csv(out / "uncertainty.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "artifacts/runs/latest")
    parser.add_argument("--datasets", help="Comma-separated subset of the benchmark run")
    parser.add_argument("--column", help="Column to hide instead of the dataset target")
    parser.add_argument("--max-rows", type=int, default=100)
    parser.add_argument("--completions", type=int, default=20)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run = args.run.expanduser().resolve()
    if not (run / "run.json").is_file():
        parser.error("Pass a benchmark directory with --run")
    available = json.loads((run / "run.json").read_text())["rows"]
    names = args.datasets.split(",") if args.datasets else list(available)
    if set(names) - available.keys() or len(names) != len(set(names)):
        parser.error("Select distinct datasets from the run")
    if min(args.max_rows, args.completions) < 1 or args.seed < 0:
        parser.error("Specify positive counts and a nonnegative seed")
    out = (
        args.out
        or ROOT / "artifacts/imputation" / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    ).resolve()
    out.mkdir(parents=True, exist_ok=False)
    for name in names:
        evaluate(run / name, out / name, args)


if __name__ == "__main__":
    main()
