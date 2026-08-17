"""Tests for the training pipeline: the split, the flow's draw, and the tokenizer.

These files carried no tests at all until now, which is why several of the defects in
``IMPROVEMENTS.md`` survived multiple runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from tabjepa.data.metadata import DatasetMetadata
from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.masking import MaskingConfig, MaskSampler
from tabjepa.models.flow import ResidualFlow
from tabjepa.models.model import TabJEPAFlowModel
from tabjepa.models.tokenizer import TypeAwareTokenizer
from tabjepa.schema import ValueState
from tabjepa.train import _split_indices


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
