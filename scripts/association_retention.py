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

The association measures are re-implemented here rather than imported, because
``tabjepa.evaluation`` computes the matrix inside a larger report and needs scikit-learn.
They agree with the shipped implementation to floating-point precision; ``--verify``
checks that against an evaluation JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tabjepa.data.metadata import load_metadata
from tabjepa.schema import DatasetSchema

MAX_CATEGORIES = 100
EVALUATION_ROWS = 20_000


def compress_categories(series: pd.Series, max_categories: int = MAX_CATEGORIES) -> pd.Series:
    values = series.fillna("<MISSING>").astype(str)
    if values.nunique() <= max_categories:
        return values
    retained = set(values.value_counts().nlargest(max_categories - 1).index)
    return values.where(values.isin(retained), "<OTHER>")


def cramers_v(left: pd.Series, right: pd.Series) -> float:
    table = pd.crosstab(compress_categories(left), compress_categories(right))
    observed = table.to_numpy(dtype=np.float64)
    total = observed.sum()
    rows, columns = observed.shape
    if total <= 1 or rows < 2 or columns < 2:
        return 0.0
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / total
    chi_squared = float(np.sum((observed - expected) ** 2 / np.maximum(expected, 1e-12)))
    corrected_phi = max(0.0, chi_squared / total - ((columns - 1) * (rows - 1)) / (total - 1))
    corrected_rows = rows - ((rows - 1) ** 2) / (total - 1)
    corrected_columns = columns - ((columns - 1) ** 2) / (total - 1)
    denominator = min(corrected_rows - 1, corrected_columns - 1)
    return float(np.sqrt(corrected_phi / denominator)) if denominator > 0 else 0.0


def correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    valid = categories.notna() & values.notna()
    if int(valid.sum()) < 2:
        return 0.0
    groups = compress_categories(categories[valid]).reset_index(drop=True)
    numeric = values[valid].astype(float).reset_index(drop=True)
    mean = float(np.mean(numeric))
    denominator = float(np.sum((numeric.to_numpy() - mean) ** 2))
    if denominator == 0:
        return 0.0
    grouped = pd.DataFrame({"category": groups, "value": numeric}).groupby(
        "category", observed=True
    )["value"]
    sizes = grouped.size().to_numpy(dtype=np.float64)
    means = grouped.mean().to_numpy(dtype=np.float64)
    return float(np.sqrt(float(np.sum(sizes * (means - mean) ** 2)) / denominator))


def absolute_pearson(left: pd.Series, right: pd.Series) -> float:
    valid = left.notna() & right.notna()
    if int(valid.sum()) < 2:
        return 0.0
    first = left[valid].to_numpy(dtype=np.float64)
    second = right[valid].to_numpy(dtype=np.float64)
    if np.std(first) == 0 or np.std(second) == 0:
        return 0.0
    return float(abs(np.corrcoef(first, second)[0, 1]))


def association_matrix(frame: pd.DataFrame, schema: DatasetSchema) -> np.ndarray:
    features = schema.features
    matrix = np.eye(len(features))
    for i, left_feature in enumerate(features):
        for j in range(i + 1, len(features)):
            right_feature = features[j]
            left, right = frame[left_feature.name], frame[right_feature.name]
            if left_feature.is_numeric and right_feature.is_numeric:
                value = absolute_pearson(left, right)
            elif not left_feature.is_numeric and not right_feature.is_numeric:
                value = cramers_v(left, right)
            elif left_feature.is_numeric:
                value = correlation_ratio(right, left)
            else:
                value = correlation_ratio(left, right)
            matrix[i, j] = matrix[j, i] = value
    return matrix


def structured_pairs(real: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    size = real.shape[0]
    return [
        (i, j) for i in range(size) for j in range(i + 1, size) if real[i, j] > threshold
    ]


def retention(real: np.ndarray, candidate: np.ndarray, pairs: list[tuple[int, int]]) -> float:
    if not pairs:
        return float("nan")
    return float(
        np.mean([min(candidate[i, j], real[i, j]) / real[i, j] for i, j in pairs])
    )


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
        "--verify",
        help="Evaluation JSON to check this implementation against",
    )
    arguments = parser.parse_args()

    schema = load_metadata(arguments.metadata).schema
    real = pd.read_csv(arguments.real)
    generated = pd.read_csv(arguments.generated)
    real_matrix = association_matrix(sampled(real, arguments.seed), schema)
    candidate_matrix = association_matrix(sampled(generated, arguments.seed), schema)

    if arguments.verify:
        report = json.loads(Path(arguments.verify).read_text())
        expected_real = np.array(report["associations"]["real_matrix"])
        expected_candidate = np.array(report["associations"]["candidate_matrix"])
        print(
            "verify: max|difference| real "
            f"{np.abs(real_matrix - expected_real).max():.2e} candidate "
            f"{np.abs(candidate_matrix - expected_candidate).max():.2e}"
        )

    pairs = structured_pairs(real_matrix, arguments.threshold)
    overall = retention(real_matrix, candidate_matrix, pairs)
    print(
        f"retention={overall:.1%} over {len(pairs)} pairs with real association "
        f"above {arguments.threshold}"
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

    if arguments.bootstrap > 0:
        generator = np.random.default_rng(arguments.seed)
        draws = []
        for _ in range(arguments.bootstrap):
            resampled = generated.iloc[generator.integers(0, len(generated), len(generated))]
            draws.append(
                retention(
                    real_matrix,
                    association_matrix(sampled(resampled, arguments.seed), schema),
                    pairs,
                )
            )
        spread = float(np.std(draws))
        print(
            f"\nbootstrap over {len(generated):,} generated rows ({arguments.bootstrap} draws): "
            f"mean {np.mean(draws):.1%}, sd {spread:.2%}, 95% band ±{1.96 * spread:.2%}"
        )
        print(
            "A difference between two runs smaller than that band is sampling noise. The "
            "real matrix is shared by both runs, so its own error does not enter here."
        )


if __name__ == "__main__":
    main()
