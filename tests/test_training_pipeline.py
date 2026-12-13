"""Tests for the training pipeline: the split, the flow's draw, and the tokenizer.

These files carried no tests at all until now, which is why several of the defects in
``IMPROVEMENTS.md`` survived multiple runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from tabjepa.data.metadata import DatasetMetadata
from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.masking import MaskingConfig, MaskSampler
from tabjepa.models.flow import ResidualFlow
from tabjepa.models.model import TabJEPAFlowModel
from tabjepa.models.tokenizer import TypeAwareTokenizer
from tabjepa.schema import ValueState
from tabjepa.train import (
    _association_term,
    _build_association_reference,
    _build_schedule,
    _build_validation_set,
    _generation_score,
    _Schedule,
    _split_indices,
    _validate_flow_options,
    _weighted_representation_loss,
    validate,
)


@pytest.mark.parametrize("option", [
    "flow_sample_joint_weight", "flow_sample_readout_weight",
    "flow_sample_targeted_weight", "flow_sample_distribution_weight",
    "flow_save_final_candidates",
])
def test_retired_flow_options_fail_even_when_disabled(option: str) -> None:
    with pytest.raises(ValueError, match=f"Retired experimental flow options: {option}"):
        _validate_flow_options({"flow_epochs": 0, option: 0})


def _model_config() -> dict:
    return {
        "embedding_dim": 32,
        "context_layers": 1,
        "predictor_layers": 1,
        "flow_layers": 1,
        "attention_heads": 4,
        "feedforward_multiplier": 2,
        "dropout": 0.0,
        "numerical_rbf_bins": 8,
        "continuous_mixture_components": 2,
        "relationship_bias_strength": 0.1,
    }


def test_three_way_split_is_disjoint_and_keeps_the_previous_holdout_rows() -> None:
    """The test block must be the rows the old two-way split used for validation.

    That is what keeps evaluation numbers comparable across the change: the file the
    metrics are computed on has the same contents, it is just no longer the split
    that early stopping steered toward.
    """

    rows, seed = 1_000, 17
    train, validation, test = _split_indices(rows, 0.10, 0.10, seed)

    assert len(train) + len(validation) + len(test) == rows
    assert set(train) | set(validation) | set(test) == set(range(rows))
    assert not set(train) & set(validation)
    assert not set(train) & set(test)
    assert not set(validation) & set(test)

    previous = np.random.default_rng(seed).permutation(rows)
    assert sorted(test) == sorted(previous[:100])
    # The validation split is carved out of what used to be training data.
    assert set(validation) <= set(previous[100:])


def test_split_rejects_fractions_that_leave_no_training_rows() -> None:
    try:
        _split_indices(10, 0.6, 0.5, 1)
    except ValueError as error:
        assert "no training rows" in str(error)
    else:  # pragma: no cover - the call above must raise
        raise AssertionError("expected a ValueError")


def test_flow_time_is_stratified_reproducible_and_shared_across_columns() -> None:
    """One time per row, spread evenly over [0, 1].

    Even coverage is the point: it is an integral over time, and independent draws
    leave gaps every step. The times must stay *shared across columns* because
    ``ResidualFlow.sample`` integrates every column on one clock -- per-column times
    would train the network everywhere except the diagonal it is evaluated on.
    """

    residual = torch.zeros((64, 5, 8))
    generator = torch.Generator().manual_seed(3)

    _, time = ResidualFlow._draw(residual, generator)

    assert time.shape == (64,)
    assert float(time.min()) >= 0.0 and float(time.max()) < 1.0
    # One draw per stratum: every 1/64-wide bucket is occupied exactly once.
    buckets = torch.floor(time * 64).long()
    assert len(set(buckets.tolist())) == 64

    repeat_generator = torch.Generator().manual_seed(3)
    _, repeated = ResidualFlow._draw(residual, repeat_generator)
    assert torch.equal(time, repeated)

    other_generator = torch.Generator().manual_seed(4)
    _, different = ResidualFlow._draw(residual, other_generator)
    assert not torch.equal(time, different)


def test_masked_cells_encode_independently_of_the_value_they_hide(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """A masked cell must not carry its column's median through the value channel.

    The encoded scale puts every numeric median at exactly 0.0, and both the missing
    placeholder and the masking sentinel write 0.0 -- so before the learned mask
    embedding, an absent cell told the encoder "this is a typical value".
    """

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    tokenizer = TypeAwareTokenizer(schema, preprocessor, 32, 8).eval()
    encoded = preprocessor.transform(adult_frame)
    values = torch.from_numpy(encoded.values[:2])
    states = torch.full_like(torch.from_numpy(encoded.states[:2]), int(ValueState.OBSERVED))
    masked_states = states.clone()
    masked_states[:, 0] = int(ValueState.ARTIFICIAL_MASK)

    with torch.no_grad():
        observed_tokens = tokenizer(values, states)
        masked_tokens = tokenizer(values, masked_states)
        shifted = values.clone()
        shifted[:, 0] = 0.75
        masked_other_value = tokenizer(shifted, masked_states)

    # Masking a cell changes its token, and the token no longer depends on the value.
    assert not torch.allclose(observed_tokens[:, 0], masked_tokens[:, 0])
    assert torch.allclose(masked_tokens[:, 0], masked_other_value[:, 0], atol=1e-6)
    # Other columns are untouched.
    assert torch.allclose(observed_tokens[:, 1:], masked_tokens[:, 1:], atol=1e-6)


def test_joint_losses_match_the_separate_calls(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """The shared forward pass must not change the numbers, only how often they run."""

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    encoded = preprocessor.transform(adult_frame)
    values = torch.from_numpy(encoded.values)
    states = torch.from_numpy(encoded.states)
    model = TabJEPAFlowModel(
        schema, preprocessor, torch.eye(len(schema.features)), _model_config()
    ).eval()
    mask = MaskSampler(schema, MaskingConfig()).sample(values)

    with torch.no_grad():
        separate = model.representation_losses(values, states, mask)
        separate_flow = model.flow_loss(
            values,
            states,
            mask,
            backbone_grad=False,
            generator=torch.Generator().manual_seed(5),
        )
        combined, combined_flow = model.joint_losses(
            values, states, mask, generator=torch.Generator().manual_seed(5)
        )

    assert set(combined) == set(separate)
    for name, value in separate.items():
        assert torch.allclose(combined[name], value, atol=1e-6), name
    assert torch.allclose(combined_flow, separate_flow, atol=1e-6)


def test_ema_update_matches_the_momentum_formula(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """target <- m * target + (1 - m) * online, for every target parameter."""

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    model = TabJEPAFlowModel(
        schema, preprocessor, torch.eye(len(schema.features)), _model_config()
    )
    momentum = 0.9
    with torch.no_grad():
        for parameter in model.jepa.online_encoder.parameters():
            parameter.add_(torch.full_like(parameter, 0.5))
    before = [
        parameter.detach().clone() for parameter in model.jepa.target_encoder.parameters()
    ]
    online = [
        parameter.detach().clone() for parameter in model.jepa.online_encoder.parameters()
    ]

    model.jepa.update_target(momentum)

    after = list(model.jepa.target_encoder.parameters())
    assert len(after) == len(before) > 0
    for target_before, online_value, target_after in zip(before, online, after, strict=True):
        expected = momentum * target_before + (1.0 - momentum) * online_value
        assert torch.allclose(target_after, expected, atol=1e-6)
    # The EMA branch must never accumulate gradient.
    assert all(not parameter.requires_grad for parameter in after)


def test_mask_sampler_branch_frequencies_match_the_configuration(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """Every row gets a target, and the branch mix follows the configured probabilities."""

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    # A fixed half-mask rate makes accidental all/single outcomes negligible.
    config = MaskingConfig(
        all_mask_probability=0.30,
        single_target_probability=0.10,
        group_mask_probability=0.10,
        rare_target_probability=0.05,
        minimum_random_mask_rate=0.50,
        maximum_random_mask_rate=0.50,
    )
    sampler = MaskSampler(schema, config, preprocessor)
    encoded = preprocessor.transform(adult_frame)
    rows = 20_000
    values = torch.from_numpy(encoded.values)[
        torch.randint(len(adult_frame), (rows,), generator=torch.Generator().manual_seed(1))
    ]

    masks = sampler.sample(values, generator=torch.Generator().manual_seed(2))

    assert masks.shape == (rows, len(schema.features))
    assert bool(masks.any(dim=1).all()), "every row must have at least one target"
    all_masked = masks.all(dim=1).float().mean().item()
    single = (masks.sum(dim=1) == 1).float().mean().item()
    assert abs(all_masked - config.all_mask_probability) < 0.02
    # Single-target rows come from their own branch plus the rare-target branch, which
    # also masks exactly one column.
    singleton_groups = sum(len(group) == 1 for group in sampler.groups) / len(sampler.groups)
    expected_single = (config.single_target_probability + config.rare_target_probability
                       + config.group_mask_probability * singleton_groups)
    assert abs(single - expected_single) < 0.02


def test_rare_target_masks_an_uncommon_category_not_the_highest_id(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """Rarity comes from fitted frequencies, not from id order.

    ``metadata/adult.yaml`` declares ``sex: [Female, Male]``, so ids follow the
    declaration and the largest one is the majority class. Scoring on id magnitude
    picked exactly the wrong value.
    """

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    sex = schema.column_names.index("sex")
    frequencies = preprocessor.category_frequencies("sex")
    categories = preprocessor.categories("sex")
    rarest = categories[int(np.argmin(frequencies))]

    sampler = MaskSampler(schema, MaskingConfig(), preprocessor)
    # Rarity is read out of the table, so a single-column check is enough: the score of
    # the rare category must exceed the score of the common one.
    rarity = sampler._rarity
    column = sampler.discrete_indices.index(sex)
    rare_id = preprocessor.CATEGORY_OFFSET + categories.index(rarest)
    common_id = preprocessor.CATEGORY_OFFSET + int(np.argmax(frequencies))

    assert rarity[column, rare_id] > rarity[column, common_id]
    # Missing and unknown ids are never the interesting target.
    assert float(rarity[column, preprocessor.MISSING_ID]) == 0.0
    assert float(rarity[column, preprocessor.UNKNOWN_ID]) == 0.0


def test_flow_sampler_recovers_a_known_residual() -> None:
    """With the exact velocity field, the Euler sampler must land on the target.

    The straight-line coupling has a constant velocity ``residual_1 - residual_0``, so
    an exact field makes the integration exact regardless of the step count. This tests
    the integrator and the ``predicted + residual`` return, not the network.
    """

    flow = ResidualFlow(
        {
            "embedding_dim": 8,
            "attention_heads": 2,
            "feedforward_multiplier": 2,
            "flow_layers": 1,
            "dropout": 0.0,
        }
    ).eval()
    predicted = torch.zeros((3, 4, 8))
    queries = torch.zeros((3, 4, 8))
    memory = torch.zeros((3, 5, 8))
    padding = torch.zeros((3, 5))
    target_residual = torch.arange(3 * 4 * 8, dtype=torch.float32).reshape(3, 4, 8) / 100.0
    captured: dict[str, torch.Tensor] = {}

    def exact_velocity(residual_t, time, *args, **kwargs):
        captured.setdefault("start", residual_t.clone())
        return target_residual - captured["start"]

    flow.velocity = exact_velocity  # type: ignore[method-assign]

    sampled = flow.sample(predicted, queries, memory, padding, steps=16)

    assert torch.allclose(sampled, target_residual, atol=1e-5)


def test_build_schedule_warms_up_to_one_and_decays_to_its_floor() -> None:
    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([parameter], lr=1.0)
    total_steps = 1_000
    config = {"warmup_fraction": 0.10, "min_lr_fraction": 0.05}
    schedule = _build_schedule(optimizer, total_steps, config)

    factors = []
    for _ in range(total_steps):
        factors.append(optimizer.param_groups[0]["lr"])
        schedule.step()

    warmup = int(total_steps * 0.10)
    assert factors[0] == pytest.approx(1.0 / warmup)
    assert factors[warmup - 1] == pytest.approx(1.0)
    assert factors[:warmup] == sorted(factors[:warmup])
    assert factors[warmup:] == sorted(factors[warmup:], reverse=True)
    assert max(factors) == pytest.approx(1.0)
    assert factors[-1] == pytest.approx(0.05, abs=1e-4)


def test_validation_masks_depend_only_on_the_seed(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    from tabjepa.train import _loader

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    loader = _loader(preprocessor.transform(adult_frame), 4, False, 0)
    sampler = MaskSampler(schema, MaskingConfig(), preprocessor)

    first = _build_validation_set(loader, sampler, seed=7)
    same = _build_validation_set(loader, sampler, seed=7)
    other = _build_validation_set(loader, sampler, seed=8)

    assert all(torch.equal(a, b) for a, b in zip(first.masks, same.masks, strict=True))
    assert any(not torch.equal(a, b) for a, b in zip(first.masks, other.masks, strict=True))
    assert all(bool(mask.all()) for mask in first.unconditional_masks)


def test_one_representation_step_reaches_the_intended_parameters_only(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """The EMA branch and the flow must stay untouched by the representation loss."""

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    encoded = preprocessor.transform(adult_frame)
    model = TabJEPAFlowModel(
        schema, preprocessor, torch.eye(len(schema.features)), _model_config()
    )
    config = {
        "lambda_jepa": 1.0,
        "lambda_decode": 1.0,
        "lambda_missing": 0.5,
        "lambda_constraint": 0.5,
    }
    mask = torch.ones_like(torch.from_numpy(encoded.states), dtype=torch.bool)

    losses = model.representation_losses(
        torch.from_numpy(encoded.values), torch.from_numpy(encoded.states), mask
    )
    _weighted_representation_loss(losses, config).backward()

    def gradients(module: torch.nn.Module) -> list[bool]:
        return [parameter.grad is not None for parameter in module.parameters()]

    assert all(gradients(model.jepa.online_tokenizer))
    assert all(gradients(model.jepa.online_encoder))
    assert all(gradients(model.jepa.predictor))
    assert not any(gradients(model.jepa.target_tokenizer))
    assert not any(gradients(model.jepa.target_encoder))
    assert not any(gradients(model.flow))
    # The missing head is trained only where missingness is possible.
    for index, feature in enumerate(schema.features):
        head = model.decoder.missing_heads[index]
        received = any(parameter.grad is not None for parameter in head.parameters())
        assert received == feature.nullable, feature.name


def _validation_pieces(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata, **association: object
):
    from tabjepa.train import _loader

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    loader = _loader(preprocessor.transform(adult_frame), 4, False, 0)
    sampler = MaskSampler(schema, MaskingConfig(), preprocessor)
    reference = _build_association_reference(preprocessor, adult_frame, dict(association))
    model = TabJEPAFlowModel(
        schema, preprocessor, torch.eye(len(schema.features)), _model_config()
    ).eval()
    return model, _build_validation_set(loader, sampler, seed=5, association=reference)


def test_association_sample_rows_lifts_the_validation_cap(adult_frame, adult_metadata):
    """ """

    from tabjepa.association import association_matrix

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    base = {"association_rows": 2_000, "flow_selection": "sample_quality"}
    legacy = _build_association_reference(preprocessor, adult_frame, dict(base))
    assert legacy.rows == len(adult_frame)
    assert not legacy.bias_corrected
    np.testing.assert_array_equal(legacy.real_matrix, association_matrix(adult_frame, schema))

    lifted = _build_association_reference(
        preprocessor, adult_frame, {**base, "association_sample_rows": 2_000}
    )
    assert lifted.rows == 2_000
    corrected = _build_association_reference(
        preprocessor, adult_frame, {**base, "association_bias_correction": True}
    )
    assert corrected.bias_corrected
    np.testing.assert_allclose(
        corrected.real_matrix, association_matrix(adult_frame, schema, bias_corrected=True)
    )
    with pytest.raises(ValueError, match="association_sample_rows"):
        _build_association_reference(
            preprocessor, adult_frame, {**base, "association_sample_rows": 1}
        )


def test_association_metrics_use_the_reference_row_count_and_correction(
    adult_frame, adult_metadata, monkeypatch
):
    """The per-epoch draw must generate ``association_sample_rows`` rows (not the
    validation size) and score them with the reference's own correction."""

    import tabjepa.train as train_module

    model, validation = _validation_pieces(
        adult_frame, adult_metadata, association_rows=8,
        association_sample_rows=24, association_bias_correction=True,
    )
    reference = validation.association
    assert reference.rows == 24 and reference.bias_corrected
    encoded = reference.preprocessor.transform(adult_frame)
    values, states = torch.from_numpy(encoded.values), torch.from_numpy(encoded.states)
    requested: list[int] = []

    def fake_sample(rows, *args, **kwargs):
        requested.append(rows)
        index = torch.arange(rows) % len(values)
        return values[index], states[index]

    monkeypatch.setattr(model, "sample_unconditional", fake_sample)
    seen: list[bool] = []
    original = train_module.association_matrix

    def recording(frame, schema, bias_corrected=False):
        seen.append(bias_corrected)
        return original(frame, schema, bias_corrected=bias_corrected)

    monkeypatch.setattr(train_module, "association_matrix", recording)
    train_module._association_metrics(model, reference, torch.device("cpu"), seed=17)

    assert requested == [24]
    assert seen == [True]


def test_dispersion_ignores_reconstructed_placeholders(adult_frame, adult_metadata, monkeypatch):
    from tabjepa.train import _association_metrics, _oracle_metrics

    model, validation = _validation_pieces(adult_frame, adult_metadata, association_rows=8)
    reference = validation.association
    prep = reference.preprocessor
    derived = prep.schema.column_names.index("education-num")
    assert derived in model.decoder.reconstructed
    assert derived not in reference.numeric_columns
    encoded = prep.transform(adult_frame)
    values, states = torch.from_numpy(encoded.values), torch.from_numpy(encoded.states)
    values[:, derived] = 0.0  # the decoder's actual placeholder, rebuilt after inverse transform
    monkeypatch.setattr(model, "sample_unconditional", lambda *args, **kwargs: (values, states))
    sampled = _association_metrics(model, reference, torch.device("cpu"), seed=17)
    assert sampled["sample_std_ratio"] == pytest.approx(1.)
    cursor = 0

    def oracle_sample(hidden, **kwargs):
        nonlocal cursor
        start, cursor = cursor, cursor + len(hidden)
        return values[start:cursor], states[start:cursor]

    monkeypatch.setattr(model.decoder, "sample", oracle_sample)
    assert _oracle_metrics(model, validation, torch.device("cpu"))["oracle_std_ratio"] == pytest.approx(1.)


def _schedule_run(schedule, steps_per_epoch, epochs, optimizer, stall_from=None):
    """Drive a schedule epoch by epoch; return per-epoch LR factors and the stop epoch."""

    factors, stopped = [], None
    for epoch in range(1, epochs + 1):
        for _ in range(steps_per_epoch):
            schedule.step()
        factors.append(optimizer.param_groups[0]["lr"])
        stalled = stall_from is not None and epoch >= stall_from
        if schedule.control("stage", epoch, stalled):
            stopped = epoch
            break
    return factors, stopped


def test_cosine_schedule_mode_is_the_historical_schedule() -> None:
    parameter = torch.nn.Parameter(torch.zeros(2))
    reference_optimizer = torch.optim.AdamW([parameter], lr=1.0)
    optimizer = torch.optim.AdamW([parameter], lr=1.0)
    config = {"warmup_fraction": 0.03, "min_lr_fraction": 0.05}
    reference = _build_schedule(reference_optimizer, 50 * 10, config)
    schedule = _Schedule(optimizer, steps_per_epoch=10, max_epochs=50, config=config)
    for _ in range(500):
        reference.step()
        schedule.step()
        assert optimizer.param_groups[0]["lr"] == pytest.approx(
            reference_optimizer.param_groups[0]["lr"], abs=1e-12
        )
    # On the cosine schedule a stall still means stop, immediately.
    assert schedule.control("stage", 50, stalled=False) is False
    assert schedule.control("stage", 50, stalled=True) is True


def test_plateau_anneal_holds_the_peak_until_a_stall_then_decays_and_stops(capsys) -> None:
    """Run 20260918 hit both epoch budgets while its selection metrics were still
    improving; the remedy cannot be a larger budget-shaped cosine, because any
    early stop on one lands at a high learning rate. The plateau schedule holds
    the peak while the metric improves, then anneals for a fixed length and ends."""

    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([parameter], lr=1.0)
    schedule = _Schedule(
        optimizer, steps_per_epoch=10, max_epochs=100,
        config={"lr_schedule": "plateau_anneal", "min_lr_fraction": 0.05}, anneal_epochs=3,
    )
    factors, stopped = _schedule_run(schedule, 10, 100, optimizer, stall_from=7)

    assert stopped == 10 and schedule.anneal_reason == "plateau"
    assert factors[:7] == pytest.approx([1.0] * 7)          # peak held (warmup is 4 steps)
    assert factors[7] > factors[8] > factors[9]              # one cosine over three epochs
    assert factors[9] == pytest.approx(0.05, abs=1e-6)       # ends on the floor
    assert "anneal begins at epoch 8 (3 epochs, reason: plateau)" in capsys.readouterr().out


def test_plateau_anneal_is_forced_when_the_budget_leaves_exactly_one_anneal() -> None:
    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([parameter], lr=1.0)
    schedule = _Schedule(
        optimizer, steps_per_epoch=10, max_epochs=8,
        config={"lr_schedule": "plateau_anneal"}, anneal_epochs=3,
    )
    factors, stopped = _schedule_run(schedule, 10, 8, optimizer)
    assert stopped == 8 and schedule.anneal_reason == "budget"
    assert factors[4] == pytest.approx(1.0) and factors[-1] == pytest.approx(0.05, abs=1e-6)


def test_plateau_anneal_rejects_impossible_configurations() -> None:
    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([parameter], lr=1.0)
    with pytest.raises(ValueError, match="positive"):
        _Schedule(optimizer, 10, 10, {"lr_schedule": "plateau_anneal"}, anneal_epochs=0)
    with pytest.raises(ValueError, match="smaller than"):
        _Schedule(optimizer, 10, 10, {"lr_schedule": "plateau_anneal"}, anneal_epochs=10)
    with pytest.raises(ValueError, match="lr_schedule"):
        _Schedule(optimizer, 10, 10, {"lr_schedule": "linear"})


def test_the_association_diagnostic_is_reported_and_stable(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """Selection was blind to joint structure; this is the number that can see it.

    It has to be stable epoch to epoch to be readable as a curve, which is why the
    generator is re-seeded per call -- consecutive epochs then share their random numbers
    and a difference reflects the model rather than the draw.
    """

    model, validation = _validation_pieces(
        adult_frame,
        adult_metadata,
        association_rows=8,
        association_flow_steps=2,
        association_refinement_rounds=1,
        association_threshold=0.0,
    )
    assert validation.association is not None
    assert validation.association.rows == 8
    # The diagnostic has to sample the way the deployed sampler does, or it measures a
    # configuration nobody ships.
    assert validation.association.refinement_rounds == 1
    assert validation.association.pairs

    metrics = validate(model, validation, torch.device("cpu"), sample_associations=True)
    again = validate(model, validation, torch.device("cpu"), sample_associations=True)

    assert {"assoc_error", "assoc_retention", "sample_std_ratio"} <= set(metrics)
    assert 0.0 <= metrics["assoc_error"] <= 1.0
    assert 0.0 <= metrics["assoc_retention"] <= 1.0
    assert metrics["assoc_error"] == pytest.approx(again["assoc_error"])
    assert metrics["assoc_retention"] == pytest.approx(again["assoc_retention"])
    # Encoded-axis dispersion of the sample against the validation split: the
    # under-dispersion run 20260918 showed (raw std ratios 0.6-0.95) read here as < 1.
    assert metrics["sample_std_ratio"] > 0.0
    assert metrics["sample_std_ratio"] == pytest.approx(again["sample_std_ratio"])
    # The two numbers that partition a dispersion defect between flow and decoder:
    # the flow's own normalized-residual spread on its unconditional pass, and the
    # decoder's spread when fed *real* target embeddings.
    assert metrics["flow_residual_std"] > 0.0
    assert metrics["flow_residual_std"] == pytest.approx(again["flow_residual_std"])
    assert metrics["oracle_std_ratio"] > 0.0
    # A one-round refinement re-draws every cell, so it is all-active too and is
    # logged as well; the metric must nonetheless be the *first* (unconditional) pass.
    assert model.flow.sample_dispersion_log
    assert metrics["flow_residual_std"] == pytest.approx(model.flow.sample_dispersion_log[0])
    assert validation.association.numeric_columns
    assert len(validation.association.encoded_std) == len(validation.association.numeric_columns)

    # Off during the representation stage, where the flow is untrained.
    without = validate(model, validation, torch.device("cpu"))
    assert "assoc_error" not in without


def test_the_association_diagnostic_can_be_disabled(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    model, validation = _validation_pieces(adult_frame, adult_metadata, association_rows=0)

    assert validation.association is None
    metrics = validate(model, validation, torch.device("cpu"), sample_associations=True)
    assert "assoc_error" not in metrics


def test_the_association_term_stays_out_of_selection_until_it_is_armed() -> None:
    metrics = {
        "decode_numeric_uncond": 4.0,
        "decode_categorical_uncond": 1.0,
        "missing_uncond": 0.1,
        "constraint_uncond": 0.0,
        "assoc_error": 0.2,
    }
    config = {
        "lambda_decode": 1.0,
        "lambda_missing": 0.5,
        "lambda_constraint": 0.5,
    }

    assert _association_term(metrics, config) == 0.0
    baseline = _generation_score(metrics, config)

    armed = dict(config, lambda_association=1.5)
    assert _association_term(metrics, armed) == pytest.approx(0.3)
    assert _generation_score(metrics, armed) == pytest.approx(baseline + 0.3)
    # A run without the diagnostic must score identically either way.
    assert _association_term({"decode_numeric_uncond": 4.0}, armed) == 0.0


def test_selection_score_tracks_the_decoder_on_target_embeddings() -> None:
    """The ``*_uncond`` terms score the decoder on a constant predictor output and
    reach their floor -- the binned marginal entropy -- in a dozen epochs, after which
    they are noise. What the sampler decodes is target-space embeddings, and across
    the twelve dataset-runs of 2026-09-17 ``target_decode_*`` was still falling when
    patience on the noisy score cut the representation stage at epochs 16-30."""

    config = {"lambda_decode": 1.0, "lambda_decode_numeric": 0.5, "lambda_missing": 0.5}
    base = {
        "decode_numeric_uncond": 4.0, "decode_categorical_uncond": 1.0,
        "missing_uncond": 0.2, "constraint_uncond": 0.0,
    }
    without = _generation_score(base, config)
    with_target = _generation_score(
        {**base, "target_decode_numeric": 2.0, "target_decode_categorical": 0.1}, config
    )
    # numeric weight 0.5 x 2.0 + categorical weight 1.0 x 0.1
    assert with_target == pytest.approx(without + 1.1)
    # A sharper decoder on target embeddings is preferred at equal unconditional terms.
    assert _generation_score(
        {**base, "target_decode_numeric": 1.0, "target_decode_categorical": 0.1}, config
    ) < with_target


def test_flow_cannot_read_observed_target_embeddings() -> None:
    """Observed EMA tokens encode hidden values and must not enter the flow input."""
    torch.manual_seed(7)
    flow = ResidualFlow(_model_config()).eval()
    predicted = torch.randn(3, 4, 32)
    target = torch.randn_like(predicted)
    queries = torch.randn_like(predicted)
    memory = torch.randn(3, 5, 32)
    padding = torch.zeros(3, 5)
    mask = torch.tensor([[True, False, True, False]]).expand(3, -1)

    def loss(embeddings):
        return flow.loss(embeddings, predicted, queries, memory, padding, mask,
                         generator=torch.Generator().manual_seed(11))

    changed = target.clone()
    changed[~mask] += 100
    torch.testing.assert_close(loss(target), loss(changed), rtol=0, atol=0)
    # The network must still learn the genuinely unobserved targets.
    changed[mask] += 5
    assert not torch.isclose(loss(target), loss(changed))


@pytest.mark.parametrize('solver', ['euler', 'heun'])
def test_flow_clamps_observed_residuals_throughout_sampling(solver: str) -> None:
    flow = ResidualFlow({**_model_config(), 'flow_solver': solver})
    predicted = torch.randn(2, 3, 32)
    mask = torch.tensor([[True, False, True], [False, True, False]])
    calls = []

    def velocity(residual, time, *args):
        assert torch.count_nonzero(residual[~mask]) == 0
        calls.append(time.clone())
        return torch.ones_like(residual)

    flow.velocity = velocity
    result = flow.sample(predicted, predicted, predicted, torch.zeros(2, 3),
                         steps=4, target_mask=mask)
    torch.testing.assert_close(result[~mask], predicted[~mask])
    assert len(calls) == (8 if solver == 'heun' else 4)


def test_heun_improves_state_dependent_integration_at_equal_compute() -> None:
    """For dx/dt=x, compare both solvers to x(1)=e*x(0), using eight calls."""
    errors = {}
    predicted = torch.zeros(2, 3, 32)
    seed = 23
    initial = torch.randn(predicted.shape, generator=torch.Generator().manual_seed(seed))
    for solver, steps in [('euler', 8), ('heun', 4)]:
        flow = ResidualFlow({**_model_config(), 'flow_solver': solver})
        flow.velocity = lambda residual, time, *args: residual
        result = flow.sample(predicted, predicted, predicted, torch.zeros(2, 3), steps,
                             generator=torch.Generator().manual_seed(seed))
        errors[solver] = (result - np.e * initial).square().mean()
    assert errors['heun'] < errors['euler'] / 10


def test_clean_reconstruction_trains_value_encoder_on_all_masked_rows(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata,
) -> None:
    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    encoded = preprocessor.transform(adult_frame)
    values = torch.from_numpy(encoded.values[:8])
    states = torch.from_numpy(encoded.states[:8])
    for weight in (0.0, 0.5):
        model = TabJEPAFlowModel(
            adult_metadata.schema, preprocessor, torch.eye(values.shape[1]),
            {**_model_config(), 'clean_reconstruction_weight': weight},
        ).eval()
        losses = model.representation_losses(values, states, torch.ones_like(states).bool())
        sum(losses.values()).backward()
        gradients = [p.grad for p in model.jepa.online_tokenizer.value_modules.parameters()]
        magnitude = sum(float(g.abs().sum()) for g in gradients if g is not None)
        assert (magnitude > 0) == (weight > 0)
        assert all(p.grad is None for p in model.jepa.target_encoder.parameters())


def test_joint_restores_incoming_checkpoint_when_finetuning_regresses(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata, monkeypatch,
) -> None:
    from torch.utils.data import DataLoader, TensorDataset

    import tabjepa.train as training
    from tabjepa.config import load_config

    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    encoded = preprocessor.transform(adult_frame)
    values, states = torch.from_numpy(encoded.values), torch.from_numpy(encoded.states)
    model = TabJEPAFlowModel(adult_metadata.schema, preprocessor,
                            torch.eye(values.shape[1]), _model_config())
    initial = {name: value.clone() for name, value in model.state_dict().items()}
    scores = iter([0.0, 1.0])
    monkeypatch.setattr(training, 'validate', lambda *args, **kwargs: {'score': next(scores)})
    monkeypatch.setattr(training, '_joint_score', lambda metrics, config: metrics['score'])
    config = load_config('configs/adult-smoke.yaml')['training']
    config['joint_epochs'] = 1
    training.train_joint(model, DataLoader(TensorDataset(values, states), batch_size=4),
                         MaskSampler(adult_metadata.schema, MaskingConfig(), preprocessor),
                         torch.device('cpu'), config, None)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, initial[name], rtol=0, atol=0)


def test_normalized_flow_uses_matching_units_in_loss_and_sampling() -> None:
    torch.manual_seed(43)
    plain = ResidualFlow(_model_config()).eval()
    torch.manual_seed(43)
    normalized = ResidualFlow({**_model_config(), 'flow_normalize_residuals': True}).eval()
    predicted = torch.randn(4, 3, 32)
    residual = torch.randn_like(predicted)
    location, scale = torch.randn(3, 32), torch.rand(3, 32) + 0.1
    normalized.set_residual_statistics(location, scale)
    queries, memory, padding = predicted.clone(), torch.randn(4, 4, 32), torch.zeros(4, 4)
    mask = torch.ones(4, 3, dtype=torch.bool)
    plain_loss = plain.loss(predicted + residual, predicted, queries, memory, padding, mask,
                           generator=torch.Generator().manual_seed(1))
    scaled_loss = normalized.loss(predicted + location + scale * residual, predicted,
                                  queries, memory, padding, mask,
                                  generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(plain_loss, scaled_loss)
    plain_draw = plain.sample(predicted, queries, memory, padding, 3,
                              generator=torch.Generator().manual_seed(1))
    scaled_draw = normalized.sample(predicted, queries, memory, padding, 3,
                                    generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(scaled_draw, predicted + location + scale * (plain_draw - predicted))


def test_normalized_checkpoint_restores_fitted_statistics(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata, tmp_path,
) -> None:
    from tabjepa.checkpoint import load_checkpoint, save_checkpoint

    prep = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    config = {**_model_config(), 'flow_normalize_residuals': True}
    relationship = np.eye(len(adult_metadata.schema.features), dtype=np.float32)
    model = TabJEPAFlowModel(adult_metadata.schema, prep, torch.from_numpy(relationship), config)
    location = torch.randn(len(relationship), 32)
    model.flow.set_residual_statistics(location, torch.zeros_like(location))
    path = save_checkpoint(tmp_path / 'model.pt', model, prep, relationship, {'model': config})
    restored, _, _ = load_checkpoint(path, torch.device('cpu'))
    torch.testing.assert_close(restored.flow.residual_location, location)
    torch.testing.assert_close(restored.flow.residual_scale, torch.full_like(location, 0.05))


def _correlated_residual(columns: int, dim: int, rows: int) -> torch.Tensor:
    """Full-rank but correlated residuals: every axis clears the scale floor."""

    mixing = torch.eye(dim) + 0.35 * torch.randn(dim, dim) / dim**0.5
    base = torch.randn(rows, columns, dim) @ mixing
    return base * torch.linspace(0.4, 1.6, dim)


def test_whitening_inverts_exactly_and_gives_unit_variance_per_axis() -> None:
    """The happy path, on a covariance that is not degenerate. Whether whitening is a
    good idea is a separate question -- see the guard test below and the class comment
    on ``ResidualFlow`` -- but where it applies it must be an exact change of basis."""

    torch.manual_seed(3)
    flow = ResidualFlow({**_model_config(), 'flow_normalize_residuals': True,
                         'flow_residual_whitening': True}).eval()
    columns, dim, rows = 3, flow.output[1].in_features, 6000
    residual = _correlated_residual(columns, dim, rows)
    location = residual.mean(0)
    centered = residual - location
    covariance = torch.einsum('bcd,bce->cde', centered, centered) / rows

    flow.set_residual_covariance(location, covariance)

    assert flow.residual_whiten.shape == (columns, dim, dim)
    normalized = flow.normalize(residual)
    torch.testing.assert_close(flow.denormalize(normalized), residual, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(
        normalized.var(0, unbiased=False), torch.ones(columns, dim), atol=0.1, rtol=0
    )
    z = torch.cov(normalized[:, 0].T)
    assert float((z - torch.diag(torch.diag(z))).abs().max()) < 0.1
    # Nothing was clamped, so the recorded scales are the true eigen-standard-deviations.
    assert float(flow.residual_scale.min()) > flow.scale_floor


def test_whitening_refuses_the_degenerate_spectrum_that_broke_run_20260919() -> None:
    """The per-column residual covariance has effective rank 2.5-3.3 of 192 on every
    benchmark dataset -- a column's target embedding is dominated by that column's own
    value. Whitening it leaves ~3 unit-variance axes and ~189 pinned at the floor, so
    the flow spends its objective collapsing null directions and loses the cross-column
    structure: retention fell by 30-45 points on all four datasets of run
    20260919-203732. Calibration must refuse this rather than produce it silently."""

    torch.manual_seed(5)
    flow = ResidualFlow({**_model_config(), 'flow_normalize_residuals': True,
                         'flow_residual_whitening': True}).eval()
    columns, dim, rows = 3, flow.output[1].in_features, 4000
    loadings = torch.randn(columns, 3, dim)
    residual = torch.einsum('bck,ckd->bcd', torch.randn(rows, columns, 3), loadings) * 2.0
    residual = residual + 0.002 * torch.randn(rows, columns, dim)
    location = residual.mean(0)
    centered = residual - location
    covariance = torch.einsum('bcd,bce->cde', centered, centered) / rows

    with pytest.raises(ValueError, match="scale floor"):
        flow.set_residual_covariance(location, covariance)
    with pytest.raises(ValueError, match="effective rank"):
        flow.set_residual_covariance(location, covariance)


def test_whitened_calibration_survives_a_checkpoint_round_trip(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata, tmp_path,
) -> None:
    from tabjepa.checkpoint import load_checkpoint, save_checkpoint

    torch.manual_seed(7)
    prep = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    config = {**_model_config(), 'flow_normalize_residuals': True, 'flow_residual_whitening': True}
    relationship = np.eye(len(adult_metadata.schema.features), dtype=np.float32)
    model = TabJEPAFlowModel(adult_metadata.schema, prep, torch.from_numpy(relationship), config)
    columns, dim = len(relationship), model.flow.output[1].in_features
    residual = _correlated_residual(columns, dim, 6000)
    location = residual.mean(0)
    centered = residual - location
    model.flow.set_residual_covariance(
        location, torch.einsum('bcd,bce->cde', centered, centered) / len(residual)
    )

    path = save_checkpoint(tmp_path / 'model.pt', model, prep, relationship, {'model': config})
    restored, _, _ = load_checkpoint(path, torch.device('cpu'))

    torch.testing.assert_close(restored.flow.residual_whiten, model.flow.residual_whiten)
    torch.testing.assert_close(restored.flow.residual_unwhiten, model.flow.residual_unwhiten)
    torch.testing.assert_close(restored.flow.residual_location, model.flow.residual_location)
    torch.testing.assert_close(
        restored.flow.normalize(residual), model.flow.normalize(residual), atol=1e-5, rtol=1e-5
    )


def test_whitening_requires_normalization_and_rejects_misuse() -> None:
    with pytest.raises(ValueError, match="requires flow_normalize_residuals"):
        ResidualFlow({**_model_config(), 'flow_residual_whitening': True})
    plain = ResidualFlow({**_model_config(), 'flow_normalize_residuals': True})
    location = torch.zeros(2, plain.output[1].in_features)
    covariance = torch.eye(plain.output[1].in_features).expand(2, -1, -1)
    with pytest.raises(RuntimeError, match="flow_residual_whitening"):
        plain.set_residual_covariance(location, covariance)


def test_calibration_uses_training_residual_statistics(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata,
) -> None:
    from torch.utils.data import DataLoader, TensorDataset

    from tabjepa.train import _calibrate_flow_residuals

    prep = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    encoded = prep.transform(adult_frame)
    values, states = torch.from_numpy(encoded.values), torch.from_numpy(encoded.states)
    model = TabJEPAFlowModel(adult_metadata.schema, prep, torch.eye(values.shape[1]),
                            {**_model_config(), 'flow_normalize_residuals': True}).eval()
    with torch.no_grad():
        _, _, predicted, _, target = model._encode(values, states, torch.ones_like(states).bool())
        residual = target - predicted
    _calibrate_flow_residuals(model, DataLoader(TensorDataset(values, states), batch_size=3),
                             torch.device('cpu'))
    torch.testing.assert_close(model.flow.residual_location, residual.mean(0), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(model.flow.residual_scale,
                               residual.std(0, unbiased=False).clamp_min(0.05), atol=1e-6, rtol=1e-5)


def test_independent_initialization_preserves_exact_ema_copy(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata,
) -> None:
    prep = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    config = {**_model_config(), 'context_layers': 2, 'predictor_layers': 2,
              'flow_layers': 2, 'independent_transformer_init': True}
    model = TabJEPAFlowModel(adult_metadata.schema, prep, torch.eye(len(prep.schema.features)), config)
    for stack in [model.jepa.online_encoder.encoder, model.jepa.predictor.decoder,
                  model.flow.transformer]:
        assert not torch.equal(stack.layers[0].self_attn.in_proj_weight,
                               stack.layers[1].self_attn.in_proj_weight)
        assert not torch.equal(stack.layers[0].linear1.weight, stack.layers[1].linear1.weight)
    for online, target in zip(model.jepa.online_encoder.parameters(),
                              model.jepa.target_encoder.parameters(), strict=True):
        torch.testing.assert_close(online, target, rtol=0, atol=0)


@pytest.mark.parametrize("warm_start", [False, True])
def test_flow_only_reuses_representation_and_split(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata, tmp_path,
    warm_start,
) -> None:
    from tabjepa.checkpoint import save_checkpoint
    from tabjepa.config import load_config
    from tabjepa.train import run_flow_from_checkpoint

    config = load_config('configs/adult-smoke.yaml')
    source_csv = tmp_path / 'source.csv'
    adult_frame.to_csv(source_csv, index=False)
    config['data']['csv_path'] = str(source_csv)
    config['device'] = 'cpu'
    config['model'] = _model_config()
    config['training'].update(flow_epochs=1, association_rows=0, flow_selection='loss', flow_ema_decay=0., seed=123)
    if warm_start:
        config['training'].update(flow_initialization='checkpoint', learning_rate=0.)
    config['output']['directory'] = str(tmp_path / 'candidate')
    indices = {'train_indices': [0, 1, 2, 3, 4], 'validation_indices': [5, 6],
               'test_indices': [7], 'source_rows': len(adult_frame), 'seed': 17}
    prep = TabularPreprocessor(
        adult_metadata.schema, atom_runs=bool(config['data'].get('numeric_atom_runs', False))
    ).fit(adult_frame.iloc[:5])
    rel = np.eye(len(prep.schema.features), dtype=np.float32)
    model = TabJEPAFlowModel(prep.schema, prep, torch.from_numpy(rel), config['model'])
    source = save_checkpoint(tmp_path / 'original.pt', model, prep, rel, config, split=indices)
    # A checkpoint copied from the training server has a different metadata path,
    # although its feature/constraint schema is identical.
    payload = torch.load(source, weights_only=False)
    payload['preprocessor']['schema']['metadata']['metadata_path'] = '/training-host/adult.yaml'
    torch.save(payload, source)
    initial = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    if not warm_start:
        config['model'] = {**config['model'], 'flow_layers': 2,
                           'flow_normalize_residuals': True}
    destination = run_flow_from_checkpoint(config, source)
    payload = torch.load(destination, weights_only=False)
    for name, value in initial.items():
        if not name.startswith('flow.'):
            torch.testing.assert_close(payload['model_state'][name], value, rtol=0, atol=0)
    for key in ['train_indices', 'validation_indices', 'test_indices']:
        assert payload['split'][key] == indices[key]
    assert payload['config']['training']['joint_epochs'] == 0
    # The preprocessor is the checkpoint's, so the encoding cannot be switched here.
    config['data']['numeric_atom_runs'] = not prep.atom_runs
    with pytest.raises(ValueError, match='cannot change data.numeric_atom_runs'):
        run_flow_from_checkpoint(config, source)
    config['data']['numeric_atom_runs'] = prep.atom_runs
    if warm_start:
        for name, value in initial.items():
            torch.testing.assert_close(payload['model_state'][name], value, rtol=0, atol=0)
        config['model']['flow_layers'] = 2
        with pytest.raises(ValueError, match='cannot change model.flow_layers'):
            run_flow_from_checkpoint(config, source)
    else:
        assert payload['config']['model']['flow_layers'] == 2
        assert any(not torch.equal(payload['model_state'][name], value)
                   for name, value in initial.items() if name.startswith('flow.'))
    config['output']['directory'] = str(tmp_path)
    config['output']['checkpoint_name'] = 'original.pt'
    with pytest.raises(ValueError, match='different output'):
        run_flow_from_checkpoint(config, source)


@pytest.mark.parametrize("warm_start", [False, True])
def test_sample_selection_restores_quality_winner_despite_improving_latent_loss(
    adult_frame, adult_metadata, monkeypatch, warm_start,
) -> None:
    import tabjepa.train as training

    model, validation = _validation_pieces(
        adult_frame, adult_metadata, association_rows=8,
        association_threshold=0.0, flow_selection='sample_quality',
    )
    snapshots = []

    def fake_validate(model, validation, device, sample_associations=False, oracle=None):
        snapshots.append({k: v.clone() for k, v in model.state_dict().items()})
        epoch = len(snapshots)
        return {'flow': 4.0 - epoch, 'flow_uncond': 4.0 - epoch,
                'assoc_error': .1, 'sample_marginal_error': .1 * epoch,
                'sample_detection_error': .1 * epoch}

    monkeypatch.setattr(training, 'validate', fake_validate)
    config = {'flow_epochs': 3, 'learning_rate': .001, 'weight_decay': 0.,
              'gradient_clip_norm': 1., 'early_stopping_patience': 0,
              'flow_selection': 'sample_quality', 'flow_quality_interval': 1}
    training.train_flow(model, validation.loader,
                        MaskSampler(adult_metadata.schema, MaskingConfig()),
                        torch.device('cpu'), config, validation, preserve_flow=warm_start)
    assert any(not torch.equal(snapshots[0][k], snapshots[-1][k])
               for k in snapshots[0] if k.startswith('flow.'))
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, snapshots[0][key], rtol=0, atol=0)


def test_loss_patience_does_not_end_a_sample_quality_flow_stage(
    adult_frame, adult_metadata, monkeypatch,
) -> None:
    """Run 20260917: creditcard's flow stopped at epoch 73 of 240 on the *loss*
    criterion, with the cosine schedule still at 2.5e-4, while selection was by
    sample quality -- which on Adult kept improving until epoch 210, almost entirely
    during LR decay. Under sample-quality selection the loss plateau is reported and
    ignored; the stage runs its budget unless ``flow_quality_patience`` says otherwise."""

    import tabjepa.train as training

    model, validation = _validation_pieces(
        adult_frame, adult_metadata, association_rows=8,
        association_threshold=0.0, flow_selection='sample_quality',
    )
    epochs_seen = []

    def fake_validate(model, validation, device, sample_associations=False, oracle=None):
        epoch = len(epochs_seen) + 1
        epochs_seen.append(epoch)
        # Latent loss gets *worse* every epoch; sample quality gets better.
        return {'flow': 1.0 + epoch, 'flow_uncond': 1.0 + epoch,
                'assoc_error': 1.0 / epoch, 'sample_marginal_error': 1.0 / epoch,
                'sample_detection_error': 1.0 / epoch}

    monkeypatch.setattr(training, 'validate', fake_validate)
    config = {'flow_epochs': 5, 'learning_rate': .001, 'weight_decay': 0.,
              'gradient_clip_norm': 1., 'early_stopping_patience': 1,
              'flow_selection': 'sample_quality', 'flow_quality_interval': 1}
    training.train_flow(model, validation.loader,
                        MaskSampler(adult_metadata.schema, MaskingConfig()),
                        torch.device('cpu'), config, validation)
    assert epochs_seen == [1, 2, 3, 4, 5]


def test_flow_quality_patience_counts_stale_evaluations_and_restores_the_winner(
    adult_frame, adult_metadata, monkeypatch,
) -> None:
    import tabjepa.train as training

    model, validation = _validation_pieces(
        adult_frame, adult_metadata, association_rows=8,
        association_threshold=0.0, flow_selection='sample_quality',
    )
    snapshots = []
    quality = [.5, .2, .3, .3, .1, .1]  # best at epoch 2; stale at 3 and 4 -> stop at 4

    def fake_validate(model, validation, device, sample_associations=False, oracle=None):
        snapshots.append({k: v.clone() for k, v in model.state_dict().items()})
        value = quality[len(snapshots) - 1]
        return {'flow': 1.0, 'flow_uncond': 1.0, 'assoc_error': value,
                'sample_marginal_error': value, 'sample_detection_error': value}

    monkeypatch.setattr(training, 'validate', fake_validate)
    config = {'flow_epochs': 6, 'learning_rate': .001, 'weight_decay': 0.,
              'gradient_clip_norm': 1., 'early_stopping_patience': 0,
              'flow_selection': 'sample_quality', 'flow_quality_interval': 1,
              'flow_quality_patience': 2}
    training.train_flow(model, validation.loader,
                        MaskSampler(adult_metadata.schema, MaskingConfig()),
                        torch.device('cpu'), config, validation)
    assert len(snapshots) == 4
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, snapshots[1][key], rtol=0, atol=0)
    with pytest.raises(ValueError, match='flow_quality_patience'):
        training.train_flow(model, validation.loader,
                            MaskSampler(adult_metadata.schema, MaskingConfig()),
                            torch.device('cpu'), {**config, 'flow_quality_patience': -1},
                            validation)


def test_sample_quality_requires_its_reference(adult_frame, adult_metadata) -> None:
    from tabjepa.train import train_flow

    model, validation = _validation_pieces(adult_frame, adult_metadata, association_rows=0)
    with pytest.raises(ValueError, match='sample_quality requires'):
        train_flow(model, validation.loader, MaskSampler(adult_metadata.schema, MaskingConfig()),
                   torch.device('cpu'), {'flow_epochs': 1, 'flow_selection': 'sample_quality'},
                   validation)


def test_sample_fidelity_penalizes_marginal_shift(adult_frame, adult_metadata) -> None:
    from tabjepa.evaluation import sample_fidelity_metrics

    unchanged = sample_fidelity_metrics(adult_frame, adult_frame, adult_metadata.schema, seed=7)
    shifted = adult_frame.copy(deep=True)
    for feature in adult_metadata.schema.features:
        if feature.is_numeric:
            shifted[feature.name] = shifted[feature.name] + 10000
    changed = sample_fidelity_metrics(adult_frame, shifted, adult_metadata.schema, seed=7)
    assert unchanged['sample_marginal_error'] == pytest.approx(0.)
    assert changed['sample_marginal_error'] > unchanged['sample_marginal_error']
    assert 0 <= changed['sample_detection_error'] <= 1


def test_flow_average_preserves_calibration_and_has_no_gradients():
    from copy import deepcopy

    from tabjepa.train import _update_flow_average
    flow = ResidualFlow({**_model_config(), 'flow_normalize_residuals': True})
    flow.set_residual_statistics(torch.ones(2, 32), torch.ones(2, 32))
    average = deepcopy(flow).requires_grad_(False)
    before = next(average.parameters()).clone()
    with torch.no_grad():
        next(flow.parameters()).add_(2.)
        flow.residual_scale.fill_(3.)
    _update_flow_average(average, flow, .75)
    torch.testing.assert_close(next(average.parameters()), before + .5)
    torch.testing.assert_close(average.residual_scale, flow.residual_scale)
    assert all(p.grad is None and not p.requires_grad for p in average.parameters())


@pytest.mark.parametrize('ema_wins', [False, True])
def test_raw_and_averaged_flow_compete_without_changing_optimizer_target(
    adult_frame, adult_metadata, monkeypatch, ema_wins,
):
    import tabjepa.train as training
    model, validation = _validation_pieces(
        adult_frame, adult_metadata, association_rows=8,
        association_threshold=0., flow_selection='sample_quality')
    raw = model.flow
    snapshots = []

    def validate(model, *args, **kwargs):
        assert model.flow is raw
        snapshots.append({k: v.clone() for k, v in raw.state_dict().items()})
        return {'flow': 1., 'flow_uncond': 1., 'assoc_error': .2,
                'sample_marginal_error': .2, 'sample_detection_error': .2}

    averages = []

    def metrics(model, *args):
        assert model.flow is not raw
        averages.append({k: v.clone() for k, v in model.flow.state_dict().items()})
        value = .1 if ema_wins else .3
        return {'assoc_error': value, 'sample_marginal_error': value,
                'sample_detection_error': value}

    monkeypatch.setattr(training, 'validate', validate)
    monkeypatch.setattr(training, '_association_metrics', metrics)
    training.train_flow(model, validation.loader,
                        MaskSampler(adult_metadata.schema, MaskingConfig()), torch.device('cpu'),
                        {'flow_epochs': 2, 'flow_selection': 'sample_quality',
                         'flow_quality_interval': 1, 'flow_ema_decay': .99,
                         'learning_rate': .001, 'weight_decay': 0., 'gradient_clip_norm': 1.},
                        validation)
    assert model.flow is raw
    expected = averages[0] if ema_wins else snapshots[0]
    for k, v in raw.state_dict().items():
        torch.testing.assert_close(v, expected[k], rtol=0, atol=0)


@pytest.mark.parametrize('ema_wins', [False, True])
def test_weight_averaging_competes_under_loss_selection_too(
    adult_frame, adult_metadata, monkeypatch, ema_wins,
):
    """Heart Disease selects on loss because a sampled quality score on its 45-row
    validation split is noise -- which used to deny it weight averaging entirely, on the
    dataset with the noisiest gradients in the suite (212 rows at batch 32 is seven
    optimizer steps per epoch). Raw and averaged weights now compete on that same
    validation loss, which needs no sampling."""

    import tabjepa.train as training

    model, validation = _validation_pieces(adult_frame, adult_metadata, association_rows=0)
    raw = model.flow
    raw_seen, averaged_seen, calls = [], [], []

    def fake_validate(model_, validation_, device, sample_associations=False, oracle=None):
        assert sample_associations is False
        calls.append(model_.flow is raw)
        if model_.flow is raw:
            raw_seen.append({k: v.clone() for k, v in raw.state_dict().items()})
            value = 1.0
        else:
            averaged_seen.append({k: v.clone() for k, v in model_.flow.state_dict().items()})
            value = 0.5 if ema_wins else 2.0
        return {'flow': value, 'flow_uncond': value}

    monkeypatch.setattr(training, 'validate', fake_validate)
    training.train_flow(
        model, validation.loader, MaskSampler(adult_metadata.schema, MaskingConfig()),
        torch.device('cpu'),
        {'flow_epochs': 2, 'flow_selection': 'loss', 'flow_ema_decay': .99,
         'learning_rate': .001, 'weight_decay': 0., 'gradient_clip_norm': 1.,
         'early_stopping_patience': 0},
        validation,
    )

    # Both variants are scored every epoch, and the optimizer's module is left installed.
    assert calls == [True, False, True, False]
    assert model.flow is raw
    expected = averaged_seen[0] if ema_wins else raw_seen[0]
    for key, value in raw.state_dict().items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)


def test_loss_selection_with_averaging_counts_patience_once_per_epoch(
    adult_frame, adult_metadata, monkeypatch,
) -> None:
    """Scoring two variants must not halve the effective patience, or it would pull the
    anneal trigger (and, on the cosine schedule, the stop) forward."""

    import tabjepa.train as training

    model, validation = _validation_pieces(adult_frame, adult_metadata, association_rows=0)
    raw = model.flow
    epochs_seen = []

    def fake_validate(model_, validation_, device, sample_associations=False, oracle=None):
        if model_.flow is raw:
            epochs_seen.append(1)
        return {'flow': 1.0, 'flow_uncond': 1.0}          # never improves after epoch 1

    monkeypatch.setattr(training, 'validate', fake_validate)
    training.train_flow(
        model, validation.loader, MaskSampler(adult_metadata.schema, MaskingConfig()),
        torch.device('cpu'),
        {'flow_epochs': 10, 'flow_selection': 'loss', 'flow_ema_decay': .99,
         'learning_rate': .001, 'weight_decay': 0., 'gradient_clip_norm': 1.,
         'early_stopping_patience': 3},
        validation,
    )
    # Best at epoch 1, then three stale epochs -> stop at epoch 4, not epoch 2.
    assert len(epochs_seen) == 4


@pytest.mark.parametrize('selection', ['sample_quality', 'loss'])
def test_averaged_only_candidates_ignore_a_better_raw_score(
    adult_frame, adult_metadata, monkeypatch, selection,
) -> None:
    """``flow_selection_candidates: ema`` keeps the raw weights out of the competition.

    The raw flow scores better at every evaluation here and would be selected under the
    default. With the option on, the averaged weights from the first evaluation are
    restored instead (the second evaluation ties, so the first stays best), and the
    optimizer's module is still the one left installed."""

    import tabjepa.train as training

    quality = selection == 'sample_quality'
    association = ({'association_rows': 8, 'association_threshold': 0.,
                    'flow_selection': 'sample_quality'} if quality
                   else {'association_rows': 0})
    model, validation = _validation_pieces(adult_frame, adult_metadata, **association)
    raw = model.flow
    averaged_seen = []

    def remember():
        averaged_seen.append({k: v.clone() for k, v in model.flow.state_dict().items()})

    def fake_validate(model_, validation_, device, sample_associations=False, oracle=None):
        if model_.flow is raw:
            return {'flow': 1., 'flow_uncond': 1., 'assoc_error': .1,
                    'sample_marginal_error': .1, 'sample_detection_error': .1}
        remember()
        return {'flow': 2., 'flow_uncond': 2.}

    def fake_metrics(model_, *args):
        assert model_.flow is not raw
        remember()
        return {'assoc_error': .3, 'sample_marginal_error': .3, 'sample_detection_error': .3}

    monkeypatch.setattr(training, 'validate', fake_validate)
    monkeypatch.setattr(training, '_association_metrics', fake_metrics)
    training.train_flow(
        model, validation.loader, MaskSampler(adult_metadata.schema, MaskingConfig()),
        torch.device('cpu'),
        {'flow_epochs': 2, 'flow_selection': selection, 'flow_quality_interval': 1,
         'flow_ema_decay': .99, 'flow_selection_candidates': 'ema',
         'learning_rate': .001, 'weight_decay': 0., 'gradient_clip_norm': 1.,
         'early_stopping_patience': 0},
        validation,
    )
    assert model.flow is raw
    assert len(averaged_seen) == 2
    for key, value in raw.state_dict().items():
        torch.testing.assert_close(value, averaged_seen[0][key], rtol=0, atol=0)


@pytest.mark.parametrize('options, message', [
    ({'flow_selection_candidates': 'raw'}, "must be 'both' or 'ema'"),
    ({'flow_selection_candidates': 'ema', 'flow_ema_decay': 0.}, 'requires flow_ema_decay'),
])
def test_flow_selection_candidates_is_validated(
    adult_frame, adult_metadata, options, message,
) -> None:
    import tabjepa.train as training

    model, validation = _validation_pieces(adult_frame, adult_metadata, association_rows=0)
    with pytest.raises(ValueError, match=message):
        training.train_flow(
            model, validation.loader, MaskSampler(adult_metadata.schema, MaskingConfig()),
            torch.device('cpu'),
            {'flow_epochs': 1, 'flow_selection': 'loss', 'flow_ema_decay': .99,
             'learning_rate': .001, 'weight_decay': 0., 'gradient_clip_norm': 1., **options},
            validation,
        )


@pytest.mark.parametrize('keep', ['best', 'final', 'both'])
def test_flow_checkpoint_chooses_between_the_selected_and_the_final_weights(
    adult_frame, adult_metadata, monkeypatch, keep,
) -> None:
    """The first of three evaluations scores best, so ``best`` installs the averaged
    weights of epoch 1. ``final`` installs those of epoch 3 instead, and ``both`` keeps
    epoch 1 installed and hands epoch 3 back for the second checkpoint file. Scores,
    and therefore the patience count and the anneal trigger, are the same in all three."""

    import tabjepa.train as training

    model, validation = _validation_pieces(
        adult_frame, adult_metadata, association_rows=8, association_threshold=0.,
        flow_selection='sample_quality',
    )
    raw = model.flow
    averaged_seen = []
    scores = iter([.1, .3, .3])

    def fake_validate(model_, validation_, device, sample_associations=False, oracle=None):
        return {'flow': 1., 'flow_uncond': 1., 'assoc_error': .5,
                'sample_marginal_error': .5, 'sample_detection_error': .5}

    def fake_metrics(model_, *args):
        assert model_.flow is not raw
        averaged_seen.append({k: v.clone() for k, v in model_.flow.state_dict().items()})
        score = next(scores)
        return {'assoc_error': score, 'sample_marginal_error': score,
                'sample_detection_error': score}

    monkeypatch.setattr(training, 'validate', fake_validate)
    monkeypatch.setattr(training, '_association_metrics', fake_metrics)
    returned = training.train_flow(
        model, validation.loader, MaskSampler(adult_metadata.schema, MaskingConfig()),
        torch.device('cpu'),
        {'flow_epochs': 3, 'flow_selection': 'sample_quality', 'flow_quality_interval': 1,
         'flow_ema_decay': .9, 'flow_selection_candidates': 'ema', 'flow_checkpoint': keep,
         'learning_rate': .01, 'weight_decay': 0., 'gradient_clip_norm': 1.,
         'early_stopping_patience': 0},
        validation,
    )
    assert model.flow is raw
    assert len(averaged_seen) == 3
    first, last = averaged_seen[0], averaged_seen[2]
    assert any(not torch.equal(first[key], last[key]) for key in first)
    installed = last if keep == 'final' else first
    for key, value in raw.state_dict().items():
        torch.testing.assert_close(value, installed[key], rtol=0, atol=0)
    if keep == 'both':
        assert returned is not None and set(returned) == set(last)
        for key, value in returned.items():
            torch.testing.assert_close(value, last[key], rtol=0, atol=0)
    else:
        assert returned is None


@pytest.mark.parametrize('options, message', [
    ({'flow_checkpoint': 'last'}, "must be 'best', 'final' or 'both'"),
    ({'flow_checkpoint': 'final', 'joint_epochs': 2}, 'requires joint_epochs: 0'),
    ({'flow_checkpoint': 'both', 'flow_initialization': 'checkpoint'}, 'cannot be combined'),
])
def test_flow_checkpoint_is_validated(options, message) -> None:
    with pytest.raises(ValueError, match=message):
        _validate_flow_options(options)
    _validate_flow_options({'flow_checkpoint': 'both', 'joint_epochs': 0})


def test_flow_checkpoint_both_writes_a_second_file_that_differs_in_the_flow_only(
    adult_frame, adult_metadata, tmp_path, capsys,
) -> None:
    """End to end through the flow-only path: ``checkpoint.pt`` holds the selected flow,
    ``checkpoint-final.pt`` the end-of-stage one, and nothing else differs between them.
    ``final`` then writes that second model as the only checkpoint."""

    from tabjepa.checkpoint import load_checkpoint, save_checkpoint
    from tabjepa.config import load_config
    from tabjepa.train import final_checkpoint_path, run_flow_from_checkpoint

    config = load_config('configs/adult-smoke.yaml')
    source_csv = tmp_path / 'source.csv'
    adult_frame.to_csv(source_csv, index=False)
    config['data']['csv_path'] = str(source_csv)
    config['device'] = 'cpu'
    config['model'] = _model_config()
    # Loss selection with a learning rate large enough to overshoot: the validation
    # loss is best early and the stage still runs its three epochs.
    config['training'].update(
        flow_epochs=3, association_rows=0, flow_selection='loss', flow_ema_decay=0.,
        seed=123, flow_checkpoint='both', early_stopping_patience=0, lr_schedule='cosine',
    )
    config['training'].pop('flow_selection_candidates', None)
    config['output']['directory'] = str(tmp_path / 'candidate')
    indices = {'train_indices': [0, 1, 2, 3, 4], 'validation_indices': [5, 6],
               'test_indices': [7], 'source_rows': len(adult_frame), 'seed': 17}
    prep = TabularPreprocessor(
        adult_metadata.schema, atom_runs=bool(config['data'].get('numeric_atom_runs', False))
    ).fit(adult_frame.iloc[:5])
    rel = np.eye(len(prep.schema.features), dtype=np.float32)
    model = TabJEPAFlowModel(prep.schema, prep, torch.from_numpy(rel), config['model'])
    source = save_checkpoint(tmp_path / 'original.pt', model, prep, rel, config, split=indices)
    destination = run_flow_from_checkpoint(config, source)
    final = final_checkpoint_path(destination)
    assert final.name == 'checkpoint-final.pt' and final.is_file()
    selected_state = torch.load(destination, weights_only=False)['model_state']
    final_state = torch.load(final, weights_only=False)['model_state']
    assert set(selected_state) == set(final_state)
    for name, value in selected_state.items():
        if not name.startswith('flow.'):
            torch.testing.assert_close(final_state[name], value, rtol=0, atol=0)
    # Both files load as complete models.
    load_checkpoint(final, torch.device('cpu'))
    # Without the option no second file is written.
    config['training']['flow_checkpoint'] = 'best'
    config['output']['directory'] = str(tmp_path / 'plain')
    plain = run_flow_from_checkpoint(config, source)
    assert not final_checkpoint_path(plain).exists()
    plain_state = torch.load(plain, weights_only=False)['model_state']
    for name, value in selected_state.items():
        torch.testing.assert_close(plain_state[name], value, rtol=0, atol=0)
    # ``final`` writes one file: the model ``both`` put in checkpoint-final.pt. The
    # closing summary says so, because its stage line still names the best epoch.
    assert 'whichever epoch the flow line' not in ' '.join(capsys.readouterr().out.split())
    config['training']['flow_checkpoint'] = 'final'
    config['output']['directory'] = str(tmp_path / 'kept-final')
    kept = run_flow_from_checkpoint(config, source)
    assert not final_checkpoint_path(kept).exists()
    kept_state = torch.load(kept, weights_only=False)['model_state']
    for name, value in final_state.items():
        torch.testing.assert_close(kept_state[name], value, rtol=0, atol=0)
    assert 'whichever epoch the flow line' in ' '.join(capsys.readouterr().out.split())


def test_training_seed_cli_preserves_split_seed(monkeypatch):
    import sys

    import tabjepa.train as training
    seen = []
    monkeypatch.setattr(sys, 'argv', ['tabjepa-train', '--config', 'configs/adult-smoke.yaml',
                                      '--training-seed', '123'])
    monkeypatch.setattr(training, 'run', seen.append)
    training.main()
    assert seen[0]['seed'] == 17
    assert seen[0]['training']['seed'] == 123


def test_batched_fetch_yields_exactly_the_batches_the_row_path_would(
    adult_frame, adult_metadata,
) -> None:
    """``__getitems__`` replaces `batch_size` Python-level row lookups with one
    gather. It must change only the cost: same rows, same order, same dtypes.

    Guarded by a test rather than by inspection because it depends on PyTorch
    preferring ``__getitems__`` in its map-style fetcher. If a future version
    stops doing that, ``_loader``'s collate raises -- and this test fails first.
    """

    from torch.utils.data import DataLoader

    from tabjepa.data.dataset import TabularTensorDataset
    from tabjepa.train import _loader

    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    encoded = preprocessor.transform(adult_frame)

    class RowAtATime(TabularTensorDataset):
        """The pre-``__getitems__`` behaviour: one row per call, default collate."""

        __getitems__ = None

    torch.manual_seed(5)
    reference = [
        (values.clone(), states.clone())
        for values, states in DataLoader(
            RowAtATime(encoded), batch_size=3, shuffle=True, drop_last=False
        )
    ]
    torch.manual_seed(5)
    batched = [
        (values.clone(), states.clone())
        for values, states in _loader(encoded, batch_size=3, shuffle=True, num_workers=0)
    ]

    assert len(batched) == len(reference) > 1
    for (got_values, got_states), (want_values, want_states) in zip(
        batched, reference, strict=True
    ):
        torch.testing.assert_close(got_values, want_values, rtol=0, atol=0)
        torch.testing.assert_close(got_states, want_states, rtol=0, atol=0)
        assert got_values.dtype is want_values.dtype
        assert got_states.dtype is want_states.dtype


def test_flow_stage_reuses_the_frozen_oracle_instead_of_recomputing_it(
    adult_frame, adult_metadata, monkeypatch,
) -> None:
    """The oracle decodes real EMA latents with the generation decoder. Both are
    frozen for the whole flow stage, so its value cannot change between epochs --
    run 20260917 recomputed it 240 times per dataset and logged one distinct
    value each time. It must now be computed once, and still be reported."""

    import tabjepa.train as training

    model, validation = _validation_pieces(
        adult_frame, adult_metadata, association_rows=8,
        association_threshold=0.0, flow_selection='sample_quality',
    )
    calls = []
    real_oracle = training._oracle_metrics

    def counted(model, validation, device):
        calls.append(1)
        return real_oracle(model, validation, device)

    reported = []

    def fake_validate(model, validation, device, sample_associations=False, oracle=None):
        assert oracle is not None, "the flow stage must pass its cached oracle"
        reported.append(dict(oracle))
        return {'flow': 1.0, 'flow_uncond': 1.0, 'assoc_error': .2,
                'sample_marginal_error': .2, 'sample_detection_error': .2, **oracle}

    monkeypatch.setattr(training, '_oracle_metrics', counted)
    monkeypatch.setattr(training, 'validate', fake_validate)
    training.train_flow(
        model, validation.loader, MaskSampler(adult_metadata.schema, MaskingConfig()),
        torch.device('cpu'),
        {'flow_epochs': 4, 'learning_rate': .001, 'weight_decay': 0.,
         'gradient_clip_norm': 1., 'early_stopping_patience': 0,
         'flow_selection': 'sample_quality', 'flow_quality_interval': 1},
        validation,
    )

    assert len(calls) == 1
    assert len(reported) == 4
    assert all(item == reported[0] for item in reported)
    assert 'oracle_assoc_error' in reported[0]
