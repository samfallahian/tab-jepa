from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from tabjepa.data.metadata import DatasetMetadata
from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.masking import MaskingConfig, MaskSampler
from tabjepa.matching import PredictiveMatcher
from tabjepa.models.decoders import MixtureLogisticHead
from tabjepa.models.model import RepresentationModel
from tabjepa.schema import ConstraintSpec, DatasetSchema, FeatureKind, FeatureSpec, ValueState
from tabjepa.synthesis import (
    encode_conditions,
    encode_imputation,
    synthesize,
)


def _model_config() -> dict:
    return {
        "embedding_dim": 32,
        "context_layers": 1,
        "predictor_layers": 1,
        "attention_heads": 4,
        "feedforward_multiplier": 2,
        "dropout": 0.0,
        "numerical_rbf_bins": 8,
        "continuous_mixture_components": 2,
        "relationship_bias_strength": 0.1,
    }


def test_model_losses_backward(adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata) -> None:
    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    encoded = preprocessor.transform(adult_frame)
    values = torch.from_numpy(encoded.values[:4])
    states = torch.from_numpy(encoded.states[:4])
    relationships = torch.eye(len(schema.features))
    model = RepresentationModel(schema, preprocessor, relationships, _model_config())
    mask = MaskSampler(schema, MaskingConfig()).sample(values)

    representation = model.representation_losses(values, states, mask)
    assert set(representation) == {
        "jepa",
        "decode_numeric",
        "decode_categorical",
        "missing",
        "constraint",
    }
    assert torch.isfinite(representation["constraint"])
    assert representation["constraint"] >= 0
    # Both families are now negative log *probabilities*, so neither can go below
    # zero and cancel the other out.
    assert representation["decode_numeric"] >= 0
    assert representation["decode_categorical"] >= 0
    representation_total = sum(representation.values())
    assert torch.isfinite(representation_total)
    representation_total.backward()


def test_collapse_diagnostics_are_reported_on_request(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    encoded = preprocessor.transform(adult_frame)
    values = torch.from_numpy(encoded.values)
    states = torch.from_numpy(encoded.states)
    model = RepresentationModel(
        schema, preprocessor, torch.eye(len(schema.features)), _model_config()
    ).eval()
    mask = torch.ones_like(states, dtype=torch.bool)

    with torch.no_grad():
        metrics = model.representation_losses(values, states, mask, diagnostics=True)

    assert {"target_std", "target_rank"} <= set(metrics)
    assert metrics["target_std"] > 0
    # Effective rank lives in [1, embedding_dim] for anything that has not collapsed.
    assert 1.0 <= float(metrics["target_rank"]) <= _model_config()["embedding_dim"]


def test_numeric_bins_tile_the_encoded_axis_and_bound_the_loss(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """The decode bin of one knot must end exactly where the next one starts.

    Overlapping bins would let a broad mixture component cover a tied value and its
    neighbours at once, which removes the incentive to reproduce the tie's mass --
    the whole point of the discretized likelihood. Non-overlap also keeps every bin
    probability at or below one, which is what bounds the loss below by zero.
    """

    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    knots = torch.from_numpy(preprocessor.encoded_quantile_knots("hours-per-week"))
    head = MixtureLogisticHead(8, 3, zero_inflated=False, quantile_knots=knots)

    lower, upper = head.bin_edges(knots.float())

    assert torch.allclose(upper[:-1], lower[1:], atol=1e-6)
    assert float(lower[0]) == pytest.approx(-1.0)
    assert float(upper[-1]) == pytest.approx(1.0)

    generator = torch.Generator().manual_seed(11)
    hidden = torch.randn((knots.numel(), 8), generator=generator) * 3.0
    losses = head.negative_log_likelihood(hidden, knots.float(), zero_value=0.0)

    assert torch.isfinite(losses).all()
    assert float(losses.min().detach()) >= 0.0


def _rejection_schema() -> DatasetSchema:
    return DatasetSchema(
        name="toy",
        features=(
            FeatureSpec(name="tag", kind=FeatureKind.COUNT, lower=0, upper=10**9),
            FeatureSpec(name="c", kind=FeatureKind.CATEGORICAL, categories=("A", "B")),
        ),
        constraints=(),
    )


def test_partial_mapping_accepts_an_observed_unmapped_source_for_imputation() -> None:
    """An unmapped flag permits any amount outside the reserved set."""

    from tabjepa.synthesis import _validate_observed_constraints

    schema = DatasetSchema(
        name="toy_paid",
        features=(
            FeatureSpec(name="flag", kind=FeatureKind.BOOLEAN, categories=("NO", "YES")),
            FeatureSpec(name="paid", kind=FeatureKind.CONTINUOUS, lower=0, decimal_places=2),
        ),
        constraints=(
            ConstraintSpec(
                name="unpaid_has_zero",
                kind="derived_mapping",
                parameters={
                    "source": "flag",
                    "target": "paid",
                    "exclusive": True,
                    "mapping": {"NO": 0},
                },
            ),
        ),
    )
    training = pd.DataFrame({"flag": ["NO", "YES", "YES"], "paid": [0.0, 512.3, 90.0]})
    preprocessor = TabularPreprocessor(schema).fit(training)

    _validate_observed_constraints(
        preprocessor, pd.DataFrame({"flag": ["YES", "NO", pd.NA], "paid": [512.3, 0.0, 0.0]})
    )
    with pytest.raises(ValueError, match="unpaid_has_zero"):
        _validate_observed_constraints(preprocessor, pd.DataFrame({"flag": ["YES"], "paid": [0.0]}))


def test_adult_row_specific_conditions_are_encoded_as_immutable_context(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    conditions = pd.DataFrame(
        {
            "income": ["<=50K", ">50K"],
            "occupation": [pd.NA, "Exec-managerial"],
        }
    )

    batch = encode_conditions(preprocessor, conditions)
    income_index = adult_metadata.schema.column_names.index("income")
    occupation_index = adult_metadata.schema.column_names.index("occupation")
    age_index = adult_metadata.schema.column_names.index("age")

    assert batch.mask[:, income_index].all()
    assert batch.mask[:, occupation_index].all()
    assert not batch.mask[:, age_index].any()
    assert batch.encoded.states[0, occupation_index] == int(ValueState.NATURAL_MISSING)
    assert batch.encoded.states[0, age_index] == int(ValueState.ARTIFICIAL_MASK)


def test_conditions_reject_unknown_categories_and_invalid_numeric_values(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)

    with pytest.raises(ValueError, match="Unknown values.*income"):
        encode_conditions(preprocessor, {"income": "maybe"}, rows=1)
    with pytest.raises(ValueError, match="above 100"):
        encode_conditions(preprocessor, {"age": 101}, rows=1)
    with pytest.raises(ValueError, match="education_matches_education_num"):
        encode_conditions(
            preprocessor,
            {"education": "Bachelors", "education-num": 1},
            rows=1,
        )


def test_imputation_uses_a_per_cell_context_mask(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    incomplete = adult_frame.iloc[:2].copy()
    incomplete.loc[incomplete.index[0], "age"] = np.nan
    incomplete.loc[incomplete.index[1], "income"] = pd.NA
    incomplete = incomplete.drop(columns=["occupation"])

    batch = encode_imputation(preprocessor, incomplete)
    age = adult_metadata.schema.column_names.index("age")
    income = adult_metadata.schema.column_names.index("income")
    occupation = adult_metadata.schema.column_names.index("occupation")

    assert not batch.mask[0, age]
    assert batch.mask[1, age]
    assert batch.mask[0, income]
    assert not batch.mask[1, income]
    assert not batch.mask[:, occupation].any()
    assert batch.encoded.states[0, age] == int(ValueState.ARTIFICIAL_MASK)
    assert batch.encoded.states[1, income] == int(ValueState.ARTIFICIAL_MASK)
    assert np.all(batch.encoded.states[:, occupation] == int(ValueState.ARTIFICIAL_MASK))


def test_a_null_in_a_non_nullable_column_cannot_be_context(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    incomplete = adult_frame.iloc[:2].copy()
    incomplete["age"] = np.nan
    targets = incomplete.isna()
    targets["age"] = False

    with pytest.raises(ValueError, match="not nullable"):
        encode_imputation(preprocessor, incomplete, targets)


def test_a_reconstructed_derived_column_is_not_modelled(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """No decode loss, no draw, no constraint penalty -- and still consistent output.

    ``education-num`` is a deterministic function of ``education`` whose source cannot be
    missing, so reconstruction covers every row. Training a head for it spent capacity on
    a lookup and the model still disagreed with the mapping on ~45% of sampled rows.
    """

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    model = RepresentationModel(
        schema, preprocessor, torch.eye(len(schema.features)), _model_config()
    )
    education_num = schema.column_names.index("education-num")
    assert model.decoder.reconstructed == frozenset({education_num})

    encoded = preprocessor.transform(adult_frame)
    values = torch.from_numpy(encoded.values)
    states = torch.from_numpy(encoded.states)
    mask = torch.ones_like(states, dtype=torch.bool)
    losses = model.representation_losses(values, states, mask)
    sum(losses.values()).backward()

    # The head receives no gradient at all.
    head = model.decoder.value_heads[education_num]
    assert all(parameter.grad is None for parameter in head.parameters())
    # Its neighbours still do.
    other = model.decoder.value_heads[schema.column_names.index("age")]
    assert all(parameter.grad is not None for parameter in other.parameters())

    # And the sampled output is exactly the mapping, not the model's guess.
    model.eval()
    frame, report = synthesize(PredictiveMatcher(model.jepa, preprocessor, adult_frame), rows=16)
    expected = frame["education"].map(
        next(
            constraint.parameters["mapping"]
            for constraint in schema.constraints
            if constraint.kind == "derived_mapping"
        )
    )
    assert frame["education-num"].tolist() == expected.tolist()
    # Reconstruction happens before the constraint pass, so it is no longer reported as
    # a repair.
    assert report.repairs.get("education_matches_education_num", 0) == 0


@pytest.mark.parametrize("mean", [-2.0, 2.0])
def test_truncated_logistic_sampling_matches_tail_probability(mean: float) -> None:
    import math

    head = MixtureLogisticHead(1, 1, False, torch.linspace(-1, 1, 101))
    with torch.no_grad():
        head.projection.weight.zero_()
        head.projection.bias.copy_(torch.tensor([0.0, mean, math.log(0.05)]))
    draws = head.sample(torch.zeros(30000, 1), 0.0, generator=torch.Generator().manual_seed(17))
    # In these far tails the truncated logistic is almost exponential:
    # P(distance from the near boundary > .05) = exp(-1).
    interior = draws > -0.95 if mean < 0 else draws < 0.95
    assert float(interior.float().mean()) == pytest.approx(math.exp(-1), abs=0.012)
    assert float(((draws == -1) | (draws == 1)).float().mean()) < 0.001
    assert torch.isfinite(draws).all()


def test_separate_clean_head_trains_encoder_without_changing_generation_head(
    adult_frame: pd.DataFrame,
    adult_metadata: DatasetMetadata,
) -> None:
    prep = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    encoded = prep.transform(adult_frame)
    values, states = torch.from_numpy(encoded.values), torch.from_numpy(encoded.states)
    model = RepresentationModel(
        adult_metadata.schema,
        prep,
        torch.eye(values.shape[1]),
        {**_model_config(), "separate_decoder_heads": True, "clean_reconstruction_weight": 0.25},
    ).eval()
    clean, _ = model.jepa.encode_online(values, states)
    terms = model.clean_decoder.loss(clean[:, 1:], values, states)
    (terms.numeric + terms.categorical + terms.missing).backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.jepa.online_tokenizer.value_modules.parameters()
    )
    assert all(p.grad is None for p in model.decoder.parameters())
    assert all(p.grad is None for p in model.predictor_decoder.parameters())
    assert all(p.grad is None for p in model.jepa.target_encoder.parameters())


def test_target_is_deterministic_immediately_after_construction(
    adult_frame: pd.DataFrame,
    adult_metadata: DatasetMetadata,
) -> None:
    prep = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    encoded = prep.transform(adult_frame)
    model = RepresentationModel(
        adult_metadata.schema,
        prep,
        torch.eye(len(prep.schema.features)),
        {**_model_config(), "dropout": 0.5},
    )
    values, states = torch.from_numpy(encoded.values), torch.from_numpy(encoded.states)
    torch.testing.assert_close(
        model.jepa.encode_target(values, states),
        model.jepa.encode_target(values, states),
        rtol=0,
        atol=0,
    )


def test_within_column_diagnostic_detects_column_identity_collapse() -> None:
    from tabjepa.models.jepa import TabJEPA

    target = torch.randn(1, 5, 32).expand(16, -1, -1).clone()
    metrics = TabJEPA.collapse_diagnostics(target, torch.ones(16, 5, dtype=torch.bool))
    assert metrics["target_std"] > 0
    assert metrics["target_within_std"] == 0


def test_separate_generation_head_uses_all_teacher_targets_regardless_of_mask(
    adult_frame: pd.DataFrame,
    adult_metadata: DatasetMetadata,
) -> None:
    prep = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    encoded = prep.transform(adult_frame)
    values, states = torch.from_numpy(encoded.values), torch.from_numpy(encoded.states)
    model = RepresentationModel(
        adult_metadata.schema,
        prep,
        torch.eye(values.shape[1]),
        {**_model_config(), "separate_decoder_heads": True},
    ).eval()
    predicted = torch.randn(*values.shape, 32)
    target = torch.randn_like(predicted)
    gradients = []
    for mask in [torch.ones_like(states).bool(), torch.arange(values.shape[1])[None, :] == 0]:
        model.zero_grad(set_to_none=True)
        terms = model._representation_terms(
            predicted, target, values, states, mask.expand_as(states), diagnostics=False
        )
        terms["decode_numeric"].backward()
        gradients.append(model.decoder.value_heads[0].projection.weight.grad.clone())
    torch.testing.assert_close(*gradients, rtol=0, atol=0)
