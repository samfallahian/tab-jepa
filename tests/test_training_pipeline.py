from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from tabjepa.data.metadata import DatasetMetadata
from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.masking import MaskingConfig, MaskSampler
from tabjepa.models.model import RepresentationModel
from tabjepa.models.tokenizer import TypeAwareTokenizer
from tabjepa.schema import ValueState
from tabjepa.train import (
    _build_validation_set,
    _generation_score,
    _Schedule,
    _split_indices,
    _weighted_representation_loss,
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


def test_ema_update_matches_the_momentum_formula(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """target <- m * target + (1 - m) * online, for every target parameter."""

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    model = RepresentationModel(
        schema, preprocessor, torch.eye(len(schema.features)), _model_config()
    )
    momentum = 0.9
    with torch.no_grad():
        for parameter in model.jepa.online_encoder.parameters():
            parameter.add_(torch.full_like(parameter, 0.5))
    before = [parameter.detach().clone() for parameter in model.jepa.target_encoder.parameters()]
    online = [parameter.detach().clone() for parameter in model.jepa.online_encoder.parameters()]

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
    expected_single = (
        config.single_target_probability
        + config.rare_target_probability
        + config.group_mask_probability * singleton_groups
    )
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


def test_build_schedule_warms_up_to_one_and_decays_to_its_floor() -> None:
    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([parameter], lr=1.0)
    total_steps = 1_000
    config = {"warmup_fraction": 0.10, "min_lr_fraction": 0.05}
    schedule = _Schedule(optimizer, total_steps, 1, config)

    factors = []
    for _ in range(total_steps):
        factors.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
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
    """The EMA branch must stay untouched by the representation loss."""

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    encoded = preprocessor.transform(adult_frame)
    model = RepresentationModel(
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

    # The missing head is trained only where missingness is possible.
    for index, feature in enumerate(schema.features):
        head = model.decoder.missing_heads[index]
        received = any(parameter.grad is not None for parameter in head.parameters())
        assert received == feature.nullable, feature.name


def test_plateau_anneal_holds_the_peak_until_a_stall_then_decays_and_stops(capsys) -> None:
    """Run 20260918 hit both epoch budgets while its selection metrics were still
    improving; the remedy cannot be a larger budget-shaped cosine, because any
    early stop on one lands at a high learning rate. The plateau schedule holds
    the peak while the metric improves, then anneals for a fixed length and ends."""

    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([parameter], lr=1.0)
    schedule = _Schedule(
        optimizer,
        steps_per_epoch=10,
        max_epochs=100,
        config={"lr_schedule": "plateau_anneal", "min_lr_fraction": 0.05},
        anneal_epochs=3,
    )
    factors, stopped = _schedule_run(schedule, 10, 100, optimizer, stall_from=7)

    assert stopped == 10 and schedule.anneal_reason == "plateau"
    assert factors[:7] == pytest.approx([1.0] * 7)  # peak held (warmup is 4 steps)
    assert factors[7] > factors[8] > factors[9]  # one cosine over three epochs
    assert factors[9] == pytest.approx(0.05, abs=1e-6)  # ends on the floor
    assert "anneal begins at epoch 8 (3 epochs, reason: plateau)" in capsys.readouterr().out


def test_plateau_anneal_is_forced_when_the_budget_leaves_exactly_one_anneal() -> None:
    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([parameter], lr=1.0)
    schedule = _Schedule(
        optimizer,
        steps_per_epoch=10,
        max_epochs=8,
        config={"lr_schedule": "plateau_anneal"},
        anneal_epochs=3,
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


def test_selection_score_tracks_the_decoder_on_target_embeddings() -> None:
    config = {"lambda_decode": 1.0, "lambda_decode_numeric": 0.5, "lambda_missing": 0.5}
    base = {
        "decode_numeric_uncond": 4.0,
        "decode_categorical_uncond": 1.0,
        "missing_uncond": 0.2,
        "constraint_uncond": 0.0,
    }
    without = _generation_score(base, config)
    with_target = _generation_score(
        {**base, "target_decode_numeric": 2.0, "target_decode_categorical": 0.1}, config
    )
    # numeric weight 0.5 x 2.0 + categorical weight 1.0 x 0.1
    assert with_target == pytest.approx(without + 1.1)
    # A sharper decoder on target embeddings is preferred at equal unconditional terms.
    assert (
        _generation_score(
            {**base, "target_decode_numeric": 1.0, "target_decode_categorical": 0.1}, config
        )
        < with_target
    )


def test_clean_reconstruction_trains_value_encoder_on_all_masked_rows(
    adult_frame: pd.DataFrame,
    adult_metadata: DatasetMetadata,
) -> None:
    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    encoded = preprocessor.transform(adult_frame)
    values = torch.from_numpy(encoded.values[:8])
    states = torch.from_numpy(encoded.states[:8])
    for weight in (0.0, 0.5):
        model = RepresentationModel(
            adult_metadata.schema,
            preprocessor,
            torch.eye(values.shape[1]),
            {**_model_config(), "clean_reconstruction_weight": weight},
        ).eval()
        losses = model.representation_losses(values, states, torch.ones_like(states).bool())
        sum(losses.values()).backward()
        gradients = [p.grad for p in model.jepa.online_tokenizer.value_modules.parameters()]
        magnitude = sum(float(g.abs().sum()) for g in gradients if g is not None)
        assert (magnitude > 0) == (weight > 0)
        assert all(p.grad is None for p in model.jepa.target_encoder.parameters())


def test_independent_initialization_preserves_exact_ema_copy(
    adult_frame: pd.DataFrame,
    adult_metadata: DatasetMetadata,
) -> None:
    prep = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    config = {
        **_model_config(),
        "context_layers": 2,
        "predictor_layers": 2,
        "independent_transformer_init": True,
    }
    model = RepresentationModel(
        adult_metadata.schema, prep, torch.eye(len(prep.schema.features)), config
    )
    for stack in [model.jepa.online_encoder.encoder, model.jepa.predictor.decoder]:
        assert not torch.equal(
            stack.layers[0].self_attn.in_proj_weight, stack.layers[1].self_attn.in_proj_weight
        )
        assert not torch.equal(stack.layers[0].linear1.weight, stack.layers[1].linear1.weight)
    for online, target in zip(
        model.jepa.online_encoder.parameters(), model.jepa.target_encoder.parameters(), strict=True
    ):
        torch.testing.assert_close(online, target, rtol=0, atol=0)


def test_training_seed_cli_preserves_split_seed(monkeypatch):
    import sys

    import tabjepa.train as training

    seen = []
    monkeypatch.setattr(
        sys,
        "argv",
        ["tabjepa-train", "--config", "configs/adult-smoke.yaml", "--training-seed", "123"],
    )
    monkeypatch.setattr(training, "run", seen.append)
    training.main()
    assert seen[0]["seed"] == 17
    assert seen[0]["training"]["seed"] == 123


def test_batched_fetch_yields_exactly_the_batches_the_row_path_would(
    adult_frame,
    adult_metadata,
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


def _schedule_run(schedule, steps_per_epoch, epochs, optimizer, stall_from=None):
    """Drive a schedule epoch by epoch; return per-epoch LR factors and the stop epoch."""

    factors, stopped = [], None
    for epoch in range(1, epochs + 1):
        for _ in range(steps_per_epoch):
            optimizer.step()
            schedule.step()
        factors.append(optimizer.param_groups[0]["lr"])
        stalled = stall_from is not None and epoch >= stall_from
        if schedule.control("stage", epoch, stalled):
            stopped = epoch
            break
    return factors, stopped
