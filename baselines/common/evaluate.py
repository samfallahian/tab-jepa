"""Score a baseline's synthetic CSV with the *same* evaluator TabJEPA-Flow uses.

This deliberately calls `tabjepa.evaluation.evaluate_data` rather than reimplementing
anything, and defaults `--real` to the same `artifacts/<dataset>/holdout.csv` that
`scripts/run_benchmarks.sh` passes. Same reference rows, same metric code, same seed
-- so a number here is directly comparable to a number in a TabJEPA run summary.

    python -m baselines.common.evaluate \
        --dataset bank_marketing \
        --generated baselines/output/ctgan/bank_marketing.csv \
        --output    baselines/output/ctgan/bank_marketing.eval.json

It also reports association retention over the pairs with real association above 0.2,
which is the metric this project treats as the headline for joint structure -- the
whole-matrix `association_fidelity` averages over a mostly-empty matrix and hides
exactly the failures that matter.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ._paths import ensure_tabjepa_importable

ensure_tabjepa_importable()

from tabjepa.evaluate import read_modeled_csv  # noqa: E402
from tabjepa.evaluation import _normalize_frame, evaluate_data  # noqa: E402

from .datasets import REPO_ROOT, load_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Registry name, e.g. bank_marketing")
    parser.add_argument("--generated", required=True, help="Baseline synthetic CSV")
    parser.add_argument(
        "--real",
        help="Reference CSV; defaults to the dataset's artifacts/<name>/holdout.csv",
    )
    parser.add_argument("--output", help="Evaluation JSON path")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-detection-rows", type=int, default=20_000)
    parser.add_argument("--detection-repeats", type=int, default=20)
    parser.add_argument("--association-threshold", type=float, default=0.2)
    parser.add_argument(
        "--target",
        help="Utility target column; defaults to the metadata's `role: target` column",
    )
    arguments = parser.parse_args()

    dataset = load_dataset(arguments.dataset)
    real_path = Path(arguments.real) if arguments.real else dataset.holdout_path
    if not real_path.is_file():
        raise SystemExit(
            f"Reference not found: {real_path}\n"
            "It is written by `tabjepa-train --config "
            f"{dataset.config_path.relative_to(REPO_ROOT)}`. Baselines must be scored "
            "against the same held-out rows as TabJEPA-Flow, so train it first."
        )

    real = read_modeled_csv(str(real_path), dataset.metadata)
    generated = read_modeled_csv(arguments.generated, dataset.metadata)
    train, _, test = dataset.splits()
    try:
        pd.testing.assert_frame_equal(
            _normalize_frame(real, dataset.schema, "reference"),
            _normalize_frame(test, dataset.schema, "test"),
            check_dtype=False,
            check_exact=False,
            rtol=1e-14,
            atol=1e-14,
        )
    except AssertionError:
        raise SystemExit("Reference differs from the baseline's configured test split") from None

    report = evaluate_data(
        real,
        generated,
        dataset.schema,
        target=arguments.target,
        train=train,
        detection_repeats=arguments.detection_repeats,
        association_threshold=arguments.association_threshold,
        seed=arguments.seed,
        max_detection_rows=arguments.max_detection_rows,
    )
    payload = report.to_dict()
    payload["associations_over_threshold"] = payload["associations"]["structured"]
    payload["reference"] = {
        "real_csv": str(real_path),
        "generated_csv": str(arguments.generated),
        "dataset": dataset.name,
        "seed": arguments.seed,
    }

    output = (
        Path(arguments.output)
        if arguments.output
        else Path(arguments.generated).with_suffix(".eval.json")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    aggregate = payload.get("aggregate") or {}
    utility = payload.get("utility") or {}
    detection = payload.get("detection") or {}
    over = payload["associations_over_threshold"]
    auc = detection.get("resampled", {}).get("roc_auc_mean", detection.get("roc_auc"))

    def fmt(value):
        return f"{value:.4f}" if isinstance(value, (int, float)) else "n/a"

    print(
        f"dataset={dataset.name} real_rows={len(real):,} candidate_rows={len(generated):,} "
        f"overall={fmt(aggregate.get('overall_quality_resampled', aggregate.get('overall_quality')))} "
        f"univariate={fmt(aggregate.get('univariate_fidelity'))} "
        f"associations={fmt(aggregate.get('association_fidelity'))} "
        f"roc_auc={fmt(auc)} "
        f"utility={fmt(utility.get('relative_score'))} "
        f"constraints={fmt(aggregate.get('constraint_validity'))} "
        f"retention={fmt(over.get('retention'))} over {over.get('pairs')} pairs"
    )
    print(f"output={output}")


if __name__ == "__main__":
    main()
