from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from tabjepa.data.metadata import DatasetMetadata
from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.masking import MaskingConfig, MaskSampler
from tabjepa.models.model import TabJEPAFlowModel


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


def test_model_losses_backward_and_sample(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    encoded = preprocessor.transform(adult_frame)
    values = torch.from_numpy(encoded.values[:4])
    states = torch.from_numpy(encoded.states[:4])
    relationships = torch.eye(len(schema.features))
    model = TabJEPAFlowModel(schema, preprocessor, relationships, _model_config())
    mask = MaskSampler(schema, MaskingConfig()).sample(values)

    representation = model.representation_losses(values, states, mask)
    representation_total = sum(representation.values())
    assert torch.isfinite(representation_total)
    representation_total.backward()

    model.zero_grad(set_to_none=True)
    flow = model.flow_loss(values, states, mask, backbone_grad=False)
    assert torch.isfinite(flow)
    flow.backward()

    model.eval()
    sampled_values, sampled_states = model.sample_unconditional(3, torch.device("cpu"), 2)
    assert sampled_values.shape == (3, len(schema.features))
    assert sampled_states.shape == sampled_values.shape
    assert np.isfinite(sampled_values.numpy()).all()
