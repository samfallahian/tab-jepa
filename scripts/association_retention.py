"""Association retention, with a bootstrap noise band.

``associations.quality_score`` in the evaluation JSON averages absolute error over the
whole matrix, and most column pairs carry no association in either dataset, so it read
0.919 across two runs whose individual pairs moved in both directions. The number that
tracks joint structure is *retention over the pairs that carry it*: for every pair whose
real association exceeds a threshold, how much of it the synthetic data reproduces.

That number has been computed by hand after every run in ``IMPROVEMENTS.md``. This makes
it reproducible, and adds the thing those comparisons were missing: a noise band. Both
runs of a comparison are scored against the same holdout file, so the real matrix is
identical between them and its (larger) estimation error shifts both levels equally --
it cannot explain a difference. The band that matters for comparing runs is therefore
the one from resampling the *synthetic* rows.

    python scripts/association_retention.py \\
        --real artifacts/adult/holdout.csv \\
        --generated outputs/adult-synthetic.csv \\
        --metadata metadata/adult.yaml [--bootstrap 60]

The measures come from ``tabjepa.association``, which is the same code
``tabjepa.evaluation`` and the per-epoch training diagnostic use, so the numbers here are
the numbers in the report. ``--verify path/to/evaluation.json`` asserts that against a
report the tool produced.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tabjepa.association import (
    association_matrix,
    mean_absolute_error,
    retention,
    structured_pairs,
)
from tabjepa.data.metadata import load_metadata
from tabjepa.evaluate import read_modeled_csv
from tabjepa.evaluation import _normalize_frame

EVALUATION_ROWS = 20_000


def sampled(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Match the evaluation's own subsampling so the numbers are comparable."""

    return frame.sample(min(len(frame), EVALUATION_ROWS), random_state=seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", required=True)
    parser.add_argument("--generated", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        help="Resamples of the generated rows used for the noise band; 0 disables",
    )
    parser.add_argument(
        "--bias-corrected",
        action="store_true",
        help=(
            "Use the small-sample corrected correlation ratio and |Pearson| (see "
            "tabjepa.association). Needed when the real file is small and has a "
            "high-cardinality column."
        ),
    )
    parser.add_argument(
        "--verify",
        help="Evaluation JSON to check this implementation against",
    )
    arguments = parser.parse_args()
    corrected = arguments.bias_corrected
    if arguments.verify and corrected:
        parser.error("--verify compares against the report, which is uncorrected")

    metadata = load_metadata(arguments.metadata)
    schema = metadata.schema
    real = _normalize_frame(read_modeled_csv(arguments.real, metadata), schema, "real")
    generated = _normalize_frame(read_modeled_csv(arguments.generated, metadata), schema, "candidate")
    real_matrix = association_matrix(sampled(real, arguments.seed), schema, corrected)
    candidate_matrix = association_matrix(sampled(generated, arguments.seed), schema, corrected)

    if arguments.verify:
        report = json.loads(Path(arguments.verify).read_text())
        expected_real = np.array(report["associations"]["real_matrix"])
        expected_candidate = np.array(report["associations"]["candidate_matrix"])
        np.testing.assert_allclose(real_matrix, expected_real, atol=1e-12, rtol=0)
        np.testing.assert_allclose(candidate_matrix, expected_candidate, atol=1e-12, rtol=0)
        print(
            "verify: max|difference| real "
            f"{np.abs(real_matrix - expected_real).max():.2e} candidate "
            f"{np.abs(candidate_matrix - expected_candidate).max():.2e}"
        )

    pairs = structured_pairs(real_matrix, arguments.threshold)
    overall = retention(real_matrix, candidate_matrix, pairs)
    error = mean_absolute_error(real_matrix, candidate_matrix, pairs)
    print(
        f"retention={overall:.1%} assoc_error={error:.4f} over {len(pairs)} pairs with "
        f"real association above {arguments.threshold}"
        + (" (bias-corrected measures)" if corrected else "")
    )
    names = schema.column_names
    ranked = sorted(pairs, key=lambda pair: min(candidate_matrix[pair], real_matrix[pair]) / real_matrix[pair])
    print("\nweakest pairs:")
    for i, j in ranked[:8]:
        kept = min(candidate_matrix[i, j], real_matrix[i, j]) / real_matrix[i, j]
        print(
            f"  {names[i]} x {names[j]:20s} real={real_matrix[i, j]:.3f} "
            f"synthetic={candidate_matrix[i, j]:.3f} -> {kept:.0%}"
        )

    if arguments.bootstrap > 0 and pairs:
        generator = np.random.default_rng(arguments.seed)
        draws = []
        for _ in range(arguments.bootstrap):
            resampled = generated.iloc[generator.integers(0, len(generated), len(generated))]
            draws.append(
                retention(
                    real_matrix,
                    association_matrix(sampled(resampled, arguments.seed), schema, corrected),
                    pairs,
                )
            )
        spread = float(np.std(draws))
        print(
            f"\nbootstrap over {len(generated):,} generated rows ({arguments.bootstrap} draws): "
            f"mean {np.mean(draws):.1%}, sd {spread:.2%}, 95% band ±{1.96 * spread:.2%}"
        )
        print(
            "This band assumes independent generated rows and a fixed reference. "
            "Use independent seeds for matching batches."
        )


if __name__ == "__main__":
    main()
