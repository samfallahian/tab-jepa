"""The association measures and the two summaries built on them.

These used to be private to ``evaluation.py``. They are now shared by the report, the
retention script, and the per-epoch training diagnostic, which makes them worth testing
directly: three consumers now depend on their exact behaviour.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabjepa.association import (
    absolute_pearson,
    association_matrix,
    compress_categories,
    correlation_ratio,
    cramers_v,
    mean_absolute_error,
    retention,
    structured_pairs,
)
from tabjepa.data.metadata import DatasetMetadata
from tabjepa.evaluation import evaluate_data
from tabjepa.schema import DatasetSchema, FeatureKind, FeatureSpec


def test_each_measure_separates_dependence_from_independence() -> None:
    generator = np.random.default_rng(4)
    rows = 4_000
    category = pd.Series(generator.choice(["a", "b", "c"], size=rows))
    # A numeric column whose mean depends on the category, and one that does not.
    dependent = pd.Series(category.map({"a": 0.0, "b": 5.0, "c": 10.0}) + generator.normal(0, 1, rows))
    independent = pd.Series(generator.normal(0, 1, rows))

    assert correlation_ratio(category, dependent) > 0.9
    assert correlation_ratio(category, independent) < 0.1

    # Cramér's V between a column and a relabelling of itself is one.
    assert cramers_v(category, category.map({"a": "x", "b": "y", "c": "z"})) == pytest.approx(1.0)
    assert cramers_v(category, pd.Series(generator.choice(["p", "q"], size=rows))) < 0.1

    assert absolute_pearson(dependent, dependent * -2.0) == pytest.approx(1.0)
    assert absolute_pearson(dependent, independent) < 0.1


def test_degenerate_inputs_score_zero_rather_than_raising() -> None:
    constant = pd.Series([1.0] * 10)
    varying = pd.Series(range(10), dtype=float)
    single_category = pd.Series(["only"] * 10)

    assert absolute_pearson(constant, varying) == 0.0
    assert correlation_ratio(single_category, varying) == 0.0
    assert cramers_v(single_category, single_category) == 0.0
    assert correlation_ratio(pd.Series([pd.NA] * 10), varying) == 0.0


def test_high_cardinality_columns_are_compressed() -> None:
    values = pd.Series([f"value-{index}" for index in range(250)])

    compressed = compress_categories(values, max_categories=10)

    assert compressed.nunique() == 10
    assert "<OTHER>" in set(compressed)
    assert compress_categories(pd.Series(["a", None, "b"])).tolist() == ["a", "<MISSING>", "b"]


def test_matrix_is_symmetric_with_a_unit_diagonal() -> None:
    schema = DatasetSchema(
        name="toy",
        features=(
            FeatureSpec(name="amount", kind=FeatureKind.CONTINUOUS),
            FeatureSpec(name="group", kind=FeatureKind.CATEGORICAL),
            FeatureSpec(name="count", kind=FeatureKind.COUNT),
        ),
        constraints=(),
    )
    generator = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "amount": generator.normal(size=500),
            "group": generator.choice(["a", "b"], size=500),
            "count": generator.integers(0, 5, size=500),
        }
    )

    matrix = association_matrix(frame, schema)

    assert matrix.shape == (3, 3)
    np.testing.assert_allclose(matrix, matrix.T)
    np.testing.assert_allclose(np.diag(matrix), np.ones(3))


def test_structured_pairs_retention_and_error_agree_with_their_definitions() -> None:
    real = np.array([[1.0, 0.4, 0.1], [0.4, 1.0, 0.6], [0.1, 0.6, 1.0]])
    candidate = np.array([[1.0, 0.2, 0.9], [0.2, 1.0, 0.9], [0.9, 0.9, 1.0]])

    pairs = structured_pairs(real, threshold=0.2)

    # (0, 2) is excluded: its real association is 0.1, below the threshold.
    assert pairs == ((0, 1), (1, 2))
    # 0.2/0.4 = 0.5, and 0.9 capped at 0.6/0.6 = 1.0 -> overshoot is not rewarded.
    assert retention(real, candidate, pairs) == pytest.approx(0.75)
    assert mean_absolute_error(real, candidate, pairs) == pytest.approx((0.2 + 0.3) / 2)
    assert mean_absolute_error(real, candidate, ()) == 0.0
    assert np.isnan(retention(real, candidate, ()))


def test_the_shared_matrix_is_what_the_report_publishes(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """The report, the script and the training diagnostic must agree by construction."""

    candidate = adult_frame.sample(frac=1.0, random_state=3).reset_index(drop=True)
    report = evaluate_data(adult_frame, candidate, adult_metadata.schema, seed=17)

    published = np.array(report.associations["real_matrix"])
    directly = association_matrix(
        adult_frame.sample(min(len(adult_frame), 20_000), random_state=17),
        adult_metadata.schema,
    )

    np.testing.assert_allclose(published, directly, atol=1e-12)
