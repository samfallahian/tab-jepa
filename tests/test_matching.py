"""Invariants for the JEPA predictive matching decoder."""

import numpy as np
import pandas as pd
import pytest
import torch

from tabjepa import synthesize
from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.matching import PredictiveMatcher, _pair, _predictions, _smooth_continuous
from tabjepa.models.jepa import TabJEPA
from tabjepa.schema import DatasetSchema, FeatureKind, FeatureRole, FeatureSpec, ValueState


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


def test_determinism_companions_states_and_batch_size(example):
    train, pre, jepa = example
    blocks = [("region", "code"), ("label",), ("amount",)]
    matcher = PredictiveMatcher(jepa, pre, train, blocks, minimum_group_size=4)
    first, assignments = matcher._batch(np.random.default_rng(17))
    repeat, _ = matcher._batch(np.random.default_rng(17))
    pd.testing.assert_frame_equal(first, repeat)
    for ids in assignments.values():
        assert sorted(ids) == list(range(len(train)))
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


def test_logistic_projection_changes_only_the_final_permutation(example, monkeypatch):
    from dataclasses import replace

    train, pre, jepa = example
    # Put the target first in the schema but last in the generation plan.
    target = replace(pre.schema.features[0], role=FeatureRole.TARGET)
    schema = replace(pre.schema, features=(target, *pre.schema.features[1:]))
    pre = TabularPreprocessor(schema, atom_runs=True).fit(train)
    matcher = PredictiveMatcher(jepa, pre, train, minimum_group_size=4)
    first, _ = matcher._batch(np.random.default_rng(17))
    model, scores = matcher._fit_target_projection()
    assert scores.shape == (len(train), 1)
    assert ((1, 2, 3), 0) in matcher.cache
    expected = _predictions(jepa, matcher.train, [1, 2, 3], 0)
    np.testing.assert_allclose(scores[:, 0], model.decision_function(expected))
    projected, assignments = matcher._batch(np.random.default_rng(17), (model, scores))
    pd.testing.assert_frame_equal(first.drop(columns="region"), projected.drop(columns="region"))
    assert sorted(assignments["region"]) == list(range(len(train)))
    assert projected.region.value_counts().to_dict() == train.region.value_counts().to_dict()

    fits = []

    def fit():
        fits.append(1)
        return model, scores

    monkeypatch.setattr(matcher, "_fit_target_projection", fit)
    result, report = synthesize(matcher, rows=80, seed=17)
    assert len(fits) == 1 and report.batches >= 2
    assert report.plan["target_matching"] == "logistic"
    assert "target_matching" not in matcher.plan
    assert report.training_matches == 0
    repeated, _ = synthesize(matcher, rows=80, seed=17, target_matching="logistic")
    pd.testing.assert_frame_equal(result, repeated)
    _, vector = synthesize(matcher, rows=5, target_matching="vector")
    _, conditional = synthesize(matcher, rows=5, conditions={"code": "a"})
    assert vector.plan["target_matching"] == conditional.plan["target_matching"] == "vector"
    assert len(fits) == 2


@pytest.mark.parametrize(
    "case", ["no_target", "not_last", "missing", "one_class", "multiclass", "numeric"]
)
def test_auto_matches_vector_for_ineligible_targets(example, case):
    from dataclasses import replace

    train, pre, jepa = example
    features = list(pre.schema.features)
    if case != "no_target":
        index = 3 if case == "numeric" else 2
        features[index] = replace(features[index], role=FeatureRole.TARGET)
    if case == "missing":
        train["label"] = train.label.replace("middle", "low")
    elif case == "one_class":
        train["label"] = "low"
    elif case == "multiclass":
        train["label"] = train.label.fillna("low")
    elif case == "not_last":
        train["label"] = ["low", "high"] * 20
    schema = replace(pre.schema, features=tuple(features))
    fitted = TabularPreprocessor(schema, atom_runs=True).fit(train)
    blocks = [[name] for name in train.columns] if case == "not_last" else None
    matcher = PredictiveMatcher(jepa, fitted, train, blocks)
    automatic, report = synthesize(matcher, rows=5)
    vector, _ = synthesize(matcher, rows=5, target_matching="vector")
    assert report.plan["target_matching"] == "vector"
    pd.testing.assert_frame_equal(automatic, vector)


def test_logistic_matching_rejects_incompatible_requests(example):
    from dataclasses import replace

    train, pre, jepa = example
    matcher = PredictiveMatcher(jepa, pre, train)
    with pytest.raises(ValueError, match="standalone target"):
        synthesize(matcher, rows=1, target_matching="logistic")
    with pytest.raises(ValueError, match="unconditional"):
        synthesize(matcher, conditions={"label": "low"}, target_matching="logistic")
    with pytest.raises(ValueError, match="Unknown target"):
        synthesize(matcher, rows=1, target_matching="invalid")
    for index in (2, 3):
        features = list(pre.schema.features)
        features[index] = replace(features[index], role=FeatureRole.TARGET)
        schema = replace(pre.schema, features=tuple(features))
        fitted = TabularPreprocessor(schema, atom_runs=True).fit(train)
        with pytest.raises(ValueError, match="fully observed binary"):
            synthesize(PredictiveMatcher(jepa, fitted, train), rows=1, target_matching="logistic")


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


def test_screened_matching_replenishes_partial_batches(example):
    train, pre, jepa = example
    matcher = PredictiveMatcher(jepa, pre, train, [("region", "code"), ("label",), ("amount",)])
    frame, report = synthesize(matcher, rows=80, seed=17)
    assert len(frame) == 80
    assert not pd.MultiIndex.from_frame(frame).isin(pd.MultiIndex.from_frame(train)).any()
    assert report.training_matches == 0
    pd.testing.assert_frame_equal(frame, synthesize(matcher, rows=80, seed=17)[0])


def test_screened_matching_fails_if_only_training_rows_possible(example):
    schema = DatasetSchema(
        "constant", (FeatureSpec("x", FeatureKind.COUNT), FeatureSpec("y", FeatureKind.COUNT))
    )
    frame = pd.DataFrame({"x": [1] * 20, "y": [2] * 20})
    pre = TabularPreprocessor(schema).fit(frame)
    predictor = TabJEPA(
        schema,
        pre,
        torch.eye(2),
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
    matcher = PredictiveMatcher(predictor, pre, frame, max_extra_batches=1)
    with pytest.raises(RuntimeError, match="exact copies"):
        synthesize(matcher, rows=3)


def test_fixed_companion_explicit_null_and_late_condition(example):
    frame, pre, jepa = example
    matcher = PredictiveMatcher(
        jepa, pre, frame, [["region", "code"], ["label"], ["amount"]], key_cache_mb=0
    )
    conditions = pd.DataFrame(
        {"code": ["a", "b"], "label": [None, "high"], "amount": [123.456789, 0.12345]}
    )
    result, report = synthesize(matcher, conditions=conditions)
    assert result.region.tolist() == ["alpha", "beta"]
    assert result.label.isna().tolist() == [True, False]
    assert result.amount.tolist() == conditions.amount.tolist()
    assert report.mode == "conditional" and not matcher.cache
    with pytest.raises(RuntimeError, match="exact copies"):
        synthesize(matcher, conditions=frame.iloc[:1])


def test_multiple_masks_completions_and_source_exclusion(example):
    from tabjepa import complete_rows, impute

    frame, pre, jepa = example
    matcher = PredictiveMatcher(
        jepa, pre, frame, [["region", "code"], ["label"], ["amount"]], neighbors=40
    )
    partial = frame.iloc[[20, 21]].copy()
    partial.index = [100, 200]
    targets = pd.DataFrame({"amount": [True, False], "label": [False, True]}, index=partial.index)
    # Explicitly hidden values are never inputs, even if placeholders are invalid.
    partial.loc[100, "amount"] = 999
    partial.loc[200, "label"] = "unknown"
    args = {"targets": targets, "seed": 47, "source_ids": [20, 21]}
    single, report = impute(matcher, partial, **args)
    assert report.eligibility["amount"] == {
        "minimum_eligible": 39,
        "below_neighbors": 1,
        "requests": 1,
    }
    assert single.index.tolist() == [100, 200] and report.source_exclusions == 2
    assert single.at[200, "amount"] == partial.at[200, "amount"]
    result = complete_rows(matcher, partial, completions_per_row=50, **args)
    assert result.samples.index.names == ["source_row", "completion"]
    assert not result.samples.loc[100, "amount"].eq(frame.at[20, "amount"]).any()
    assert result.samples.loc[100, "amount"].nunique() > 1
    assert result.samples.loc[200, "label"].notna().all()
    assert result.uncertainty["column"].tolist() == ["amount", "label"]
    assert result.uncertainty.at[0, "p05"] <= result.uncertainty.at[0, "p95"]
    assert result.uncertainty.at[1, "probabilities"]
    pd.testing.assert_frame_equal(
        result.samples, complete_rows(matcher, partial, completions_per_row=50, **args).samples
    )


def test_copy_screen_before_truncation_with_rejections(example, monkeypatch):
    frame, pre, jepa = example
    matcher = PredictiveMatcher(jepa, pre, frame)
    proposal = frame.copy()
    proposal.loc[3:, "amount"] = 42.75
    monkeypatch.setattr(matcher, "_batch", lambda rng, projection=None: (proposal, {}))
    result, report = synthesize(matcher, rows=4)
    assert result.index.tolist() == list(range(4))
    assert result.amount.eq(42.75).all() and report.rejected_copies == 3


def test_prefix_masks_hide_whole_blocks(example):
    from tabjepa.masking import MaskingConfig, MaskSampler

    frame, pre, _ = example
    config = MaskingConfig(
        prefix_probability=1,
        all_mask_probability=0,
        single_target_probability=0,
        group_mask_probability=0,
        rare_target_probability=0,
    )
    sampler = MaskSampler(pre.schema, config, pre, [["region", "code"], ["label"], ["amount"]])
    masks = sampler.sample(torch.from_numpy(pre.transform(frame).values))
    assert not masks[:, :2].any() and masks[:, 3].all()
    assert masks[:, 2].any() and not masks[:, 2].all()


def test_structural_absence_and_reverse_condition():
    from tabjepa import impute
    from tabjepa.schema import ConstraintSpec

    schema = DatasetSchema(
        "history",
        (
            FeatureSpec("previous", FeatureKind.COUNT),
            FeatureSpec("days", FeatureKind.COUNT, nullable=True),
            FeatureSpec("sale", FeatureKind.BOOLEAN, categories=("False", "True")),
        ),
        (
            ConstraintSpec(
                "no_history",
                "conditional_missing",
                {"if": {"column": "previous", "equals": 0}, "target": "days", "exclusive": True},
            ),
        ),
    )
    train = pd.DataFrame(
        {
            "previous": [0, 1, 0, 2] * 5,
            "days": [None, 10, None, 5] * 5,
            "sale": [True, False, True, False] * 5,
        }
    )
    pre = TabularPreprocessor(schema).fit(train)
    predictor = TabJEPA(
        schema,
        pre,
        torch.eye(3),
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
    matcher = PredictiveMatcher(predictor, pre, train)
    output, _ = synthesize(matcher, conditions={"days": None, "sale": False}, rows=3)
    assert output.previous.eq(0).all() and output.days.isna().all()
    filled, _ = impute(matcher, pd.DataFrame({"previous": [0, 1]}))
    assert pd.isna(filled.days[0]) and pd.notna(filled.days[1])
    with pytest.raises(ValueError, match="no_history"):
        synthesize(matcher, conditions={"days": None, "previous": 1})


def test_locked_companions_must_agree(example):
    frame, pre, jepa = example
    matcher = PredictiveMatcher(jepa, pre, frame, [["region", "code"], ["label"], ["amount"]])
    with pytest.raises(ValueError, match="companion"):
        synthesize(matcher, rows=1, conditions={"region": "alpha", "code": "b"})


def test_integer_code_condition_checks_textual_mapping():
    from tabjepa.constraints import derived_mapping_mismatch

    rule = {"mapping": {"10": "a", "20": "b"}}
    codes = pd.Series([10, 20, None])
    assert derived_mapping_mismatch(rule, codes, pd.Series(["b", "b", "a"])).tolist() == [
        True,
        False,
        False,
    ]
