"""Invariants for the experimental JEPA predictive matching decoder."""

import numpy as np
import pandas as pd
import pytest
import torch

from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.matching import PredictiveMatcher, _pair, _predictions, _smooth_continuous
from tabjepa.models.jepa import TabJEPA
from tabjepa.schema import DatasetSchema, FeatureKind, FeatureSpec, ValueState


@pytest.fixture
def example():
    frame = pd.DataFrame(
        {
            "region": ["alpha", "beta"] * 20,
            "code": ["a", "b"] * 20,
            "label": ["low", None, "high", "middle"] * 10,
            "amount": [0.0] * 8 + list(np.arange(1.0, 33)),
        }
    )
    schema = DatasetSchema(
        "test",
        (
            FeatureSpec("region", FeatureKind.CATEGORICAL),
            FeatureSpec("code", FeatureKind.CATEGORICAL),
            FeatureSpec("label", FeatureKind.CATEGORICAL, nullable=True),
            FeatureSpec("amount", FeatureKind.CONTINUOUS),
        ),
    )
    pre = TabularPreprocessor(schema, atom_runs=True).fit(frame)
    predictor = TabJEPA(
        schema,
        pre,
        torch.eye(4),
        {
            "embedding_dim": 16,
            "context_layers": 1,
            "predictor_layers": 1,
            "feedforward_multiplier": 2,
            "attention_heads": 2,
            "dropout": 0.1,
            "numerical_rbf_bins": 8,
        },
    ).eval()
    return frame, pre, predictor


def test_invisible_values_and_missingness_cannot_change_predictions(example):
    train, pre, jepa = example
    table = pre.transform(train)
    expected = _predictions(jepa, table, [0, 1], 2)
    table.values[:, 2:] = 0
    table.states[:, 2:] = ValueState.NATURAL_MISSING
    np.testing.assert_array_equal(_predictions(jepa, table, [0, 1], 2), expected)
    assert not np.allclose(expected[0], expected[1])


@pytest.mark.parametrize("size", [7, 8, 9, 51])
def test_pair_is_a_permutation_even_with_ties(size):
    donor = np.zeros((size, 3))
    donor[: size // 2] = 2
    query = donor[::-1]
    indices = _pair(query, donor, 4, np.random.default_rng(17))
    assert sorted(indices) == list(range(size))
    if size >= 8:
        np.testing.assert_array_equal(donor[indices], query)


@pytest.mark.parametrize("raw", [True, False])
def test_determinism_companions_states_and_batch_size(example, raw):
    train, pre, jepa = example
    blocks = [("region", "code"), ("label",), ("amount",)]
    matcher = PredictiveMatcher(None if raw else jepa, pre, train, blocks, minimum=4)
    first = matcher.sample(40, 17)
    repeat = matcher.sample(43, 17)
    assert len(repeat) == 43
    pd.testing.assert_frame_equal(first, repeat.iloc[:40])
    assert not first.equals(matcher.sample(40, 42))
    assert first.code.eq(first.region.str[0]).all()
    assert first.label.isna().sum() == 10
    assert first.amount.eq(0).sum() == 8
    assert first.amount.between(0, 32).all()
    assert not first.amount.isin(train.amount).all()
    assert np.array_equal(pre.transform(train).values, matcher.train.values)


def test_smoothing_preserves_sign_zeros_and_missing():
    values = np.array([-1, -0.5, 0, 0.2, 0.5, 1, 0.6])
    states = np.zeros(7, dtype=int)
    states[-1] = ValueState.NATURAL_MISSING
    signs = np.sign(values)
    _smooth_continuous(values, states, 0, np.random.default_rng(17))
    np.testing.assert_array_equal(np.sign(values), signs)
    assert values[-1] == 0.6


def test_matcher_rejects_invalid_blocks_and_dropout(example):
    train, pre, jepa = example
    with pytest.raises(ValueError, match="partition"):
        PredictiveMatcher(jepa, pre, train, [("region",), ("region", "label", "amount")])
    with pytest.raises(ValueError, match="not determined"):
        PredictiveMatcher(jepa, pre, train, [("region", "label"), ("code",), ("amount",)])
    with pytest.raises(ValueError, match="eval mode"):
        PredictiveMatcher(jepa.train(), pre, train, [("region", "code"), ("label",), ("amount",)])


def test_bounded_permutation_conserves_counts_even_when_two_swaps_needed():
    from tabjepa.matching import _constrain_assignment

    keys = np.arange(4.0)[:, None]
    values = np.array([3.0, 1.0, 2.0, np.nan])
    upper = np.array([1.0, 2.0, 3.0, 0.0])
    order = np.arange(4)
    _constrain_assignment(order, keys, keys, values, upper)
    np.testing.assert_array_equal(order, [1, 2, 0, 3])
    with pytest.raises(ValueError, match="No feasible"):
        _constrain_assignment(order, keys, keys, values, np.zeros(4))


def test_bounded_permutation_prefers_low_cost_swap():
    from tabjepa.matching import _constrain_assignment

    keys = np.array([[0.0], [20.0], [1.0]])
    values = np.array([3.0, 1.0, 2.0])
    order = np.arange(3)
    _constrain_assignment(order, keys, keys, values, np.array([2.0, 3.0, 4.0]))
    np.testing.assert_array_equal(order, [2, 1, 0])


def test_count_bounds_receive_decoded_prefix_only():
    schema = DatasetSchema(
        "test",
        (
            FeatureSpec("limit", FeatureKind.COUNT),
            FeatureSpec("count", FeatureKind.COUNT),
        ),
    )
    frame = pd.DataFrame({"limit": [2, 1] * 15, "count": [2, 1] * 15})
    pre = TabularPreprocessor(schema, atom_runs=True).fit(frame)

    def upper(prefix):
        assert list(prefix) == ["limit"]
        return prefix["limit"]

    matcher = PredictiveMatcher(
        None, pre, frame, [("limit",), ("count",)], minimum=20, count_bounds={"count": upper}
    )
    sample = matcher.sample(len(frame), 17)
    assert sample["count"].eq(sample["limit"]).all()
    assert sample["count"].sum() == frame["count"].sum()


def test_screened_matching_replenishes_partial_batches(example):
    train, pre, jepa = example
    matcher = PredictiveMatcher(jepa, pre, train, [("region", "code"), ("label",), ("amount",)])
    frame, rejected = matcher.sample_screened(80, 17)
    assert len(frame) == 80
    assert not pd.MultiIndex.from_frame(frame).isin(pd.MultiIndex.from_frame(train)).any()
    assert rejected >= 0
    pd.testing.assert_frame_equal(frame, matcher.sample_screened(80, 17)[0])


def test_screened_matching_fails_if_only_training_rows_possible():
    schema = DatasetSchema("constant", (
        FeatureSpec("x", FeatureKind.COUNT), FeatureSpec("y", FeatureKind.COUNT)
    ))
    frame = pd.DataFrame({"x": [1] * 20, "y": [2] * 20})
    pre = TabularPreprocessor(schema).fit(frame)
    matcher = PredictiveMatcher(None, pre, frame, [("x",), ("y",)])
    with pytest.raises(RuntimeError, match="non-copy"):
        matcher.sample_screened(3, 17, max_extra_batches=1)
