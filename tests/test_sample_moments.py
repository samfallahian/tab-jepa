from __future__ import annotations

from itertools import permutations

import pandas as pd
import pytest
import torch

from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.models.decoders import HeterogeneousDecoder, MixtureLogisticHead
from tabjepa.models.flow import ResidualFlow
from tabjepa.models.sample_moments import DecoderMomentLoss, moment_errors
from tabjepa.schema import DatasetSchema, FeatureKind, FeatureSpec


@pytest.mark.parametrize("boundary", ["truncate", "reflect"])
@pytest.mark.parametrize("zero_inflated", [False, True])
def test_numeric_probability_bins_match_sampling(boundary, zero_inflated):
    torch.manual_seed(11)
    head = MixtureLogisticHead(2, 2, zero_inflated, torch.linspace(-1, 1, 17), boundary=boundary)
    with torch.no_grad():
        head.projection.weight.zero_()
        head.projection.bias[:6] = torch.tensor([0.5, -0.5, 1.2, -0.8, -2., -0.5])
        if zero_inflated:
            head.projection.bias[-1] = 0.4
    hidden = torch.zeros(60000, 2)
    probability = head.bin_probabilities(hidden[:1], zero_value=-0.5, bins=8)
    draws = head.sample(hidden, -0.5, torch.Generator().manual_seed(7))
    histogram = torch.bincount(((draws + 1) * 4).long().clamp(0, 7), minlength=8) / len(draws)
    torch.testing.assert_close(probability.sum(-1), torch.ones(1), atol=1e-5, rtol=0)
    torch.testing.assert_close(probability[0], histogram, atol=0.008, rtol=0)
    probability[:, 0].sum().backward()
    assert torch.isfinite(head.projection.bias.grad).all()


def test_moment_loss_equals_distinct_row_u_statistic_and_does_not_clamp():
    samples = torch.tensor([[1., 2.], [-2., 1.], [0., -1.]], requires_grad=True)
    mean = torch.tensor([0.2, -0.1])
    second = torch.tensor([[2., 0.5], [0.5, 1.]])
    first_error, second_error = moment_errors(samples, mean, second)
    pairs = list(permutations(range(len(samples)), 2))
    first_manual = torch.stack([
        (samples[i] - mean) * (samples[j] - mean) for i, j in pairs
    ]).mean(0)
    products = samples[:, :, None] * samples[:, None, :]
    second_manual = torch.stack([
        (products[i] - second) * (products[j] - second) for i, j in pairs
    ]).mean(0)
    torch.testing.assert_close(first_error, first_manual)
    torch.testing.assert_close(second_error, second_manual)
    assert bool((first_error < 0).any())
    (first_error.sum() + second_error.sum()).backward()
    assert torch.isfinite(samples.grad).all()
    with pytest.raises(ValueError, match="at least two"):
        moment_errors(samples[:1], mean, second)


@pytest.mark.parametrize("initial_scale", [0.7, 1.0])
def test_expected_moment_gradient_corrects_contraction_without_shrinking_truth(initial_scale):
    # Enumerate every iid two-row batch from a symmetric two-point generator.
    # Unlike naive squared sample means, the expected loss must have no extra
    # variance penalty at the correctly dispersed solution.
    scale = torch.tensor(initial_scale, requires_grad=True)
    losses = []
    for signs in ((-1., -1.), (-1., 1.), (1., -1.), (1., 1.)):
        samples = scale * torch.tensor(signs)[:, None]
        first, second = moment_errors(samples, torch.zeros(1), torch.ones(1, 1))
        losses.append(first.sum() + second.sum())
    expected = torch.stack(losses).mean()
    expected.backward()
    assert scale.grad.item() == pytest.approx(4 * initial_scale * (initial_scale**2 - 1), abs=1e-6)


def _decoder(mixed=False, nullable=False):
    schema = DatasetSchema(name="pairs", features=(
        FeatureSpec("a", FeatureKind.CATEGORICAL, nullable=nullable),
        FeatureSpec("b", FeatureKind.CONTINUOUS if mixed else FeatureKind.CATEGORICAL),
    ))
    frame = pd.DataFrame({"a": ["a", "b", "a", "b"],
                          "b": [-1., 1., -1., 1.] if mixed else ["a", "b", "a", "b"]})
    prep = TabularPreprocessor(schema).fit(frame)
    decoder = HeterogeneousDecoder(schema, prep, {
        "embedding_dim": 2, "continuous_mixture_components": 1,
    })
    with torch.no_grad():
        for i, head in enumerate(decoder.value_heads):
            if mixed and i == 1:
                head.projection.weight.zero_()
                head.projection.bias[:] = torch.tensor([0., 0., -3.])
                head.projection.weight[1] = torch.tensor([0.35, 0.35])
            else:
                head.weight.zero_()
                head.bias.zero_()
                head.weight[prep.CATEGORY_OFFSET] = torch.tensor([3., 3.])
                head.weight[prep.CATEGORY_OFFSET + 1] = torch.tensor([-3., -3.])
    return decoder


@pytest.mark.parametrize("mixed", [False, True])
def test_joint_loss_sees_broken_pairs_with_identical_marginals(mixed):
    decoder = _decoder(mixed=mixed)
    real = torch.tensor([-1., -1., 1., 1.])[:, None, None].expand(-1, 2, 2).clone()
    broken = real.clone()
    broken[:, 1] = broken[torch.tensor([0, 2, 1, 3]), 1]
    objective = DecoderMomentLoss(decoder, real, bins=8)
    original_probs, _ = objective.features(real)
    broken_probs, _ = objective.features(broken)
    for a, b in zip(original_probs, broken_probs):
        torch.testing.assert_close(a.mean(0), b.mean(0))
    assert objective.diagnostics(real)["decoder_joint_error"] == pytest.approx(0.)
    assert objective.diagnostics(broken)["decoder_joint_error"] > 0.05
    broken.requires_grad_()
    objective(broken)["sample_joint"].backward()
    assert broken.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in decoder.parameters())
    assert all(parameter.grad is None for parameter in objective.decoder.parameters())


def test_readout_covariance_sees_contraction_with_equal_latent_variances():
    decoder = _decoder(mixed=True)
    real = torch.tensor([-1., -1., 1., 1.])[:, None, None].expand(-1, 2, 2).clone()
    contracted = real.clone()
    contracted[:, :, 1] = contracted[torch.tensor([0, 2, 1, 3]), :, 1]
    torch.testing.assert_close(contracted.var(0), real.var(0))
    objective = DecoderMomentLoss(decoder, real)
    diagnostics = objective.diagnostics(contracted)
    assert diagnostics["decoder_readout_std_ratio"] == pytest.approx(2**-0.5, abs=1e-5)
    assert diagnostics["decoder_readout_moment_error"] > 0.1
    assert objective.diagnostics(real)["decoder_readout_moment_error"] == pytest.approx(0.)


def test_missing_probability_and_reserved_categories_follow_the_sampler():
    decoder = _decoder(nullable=True)
    hidden = torch.zeros(4, 2, 2)
    objective = DecoderMomentLoss(decoder, hidden)
    probabilities, _ = objective.features(hidden)
    assert probabilities[0].shape[-1] == 3  # two real categories and missing
    expected = decoder.missing_heads[0](hidden[:, 0]).sigmoid().squeeze(-1)
    torch.testing.assert_close(probabilities[0][:, -1], expected)
    for block in probabilities:
        torch.testing.assert_close(block.sum(-1), torch.ones(4))


@pytest.mark.parametrize("option,value", [
    ("flow_sample_joint_weight", -1.), ("flow_sample_readout_weight", float("nan")),
    ("flow_sample_joint_weight", float("inf")), ("flow_sample_rows", 1),
    ("flow_sample_reference_rows", 1), ("flow_sample_bins", 1),
    ("flow_sample_steps", 0), ("flow_sample_interval", 0),
    ("flow_sample_start_epoch", 0),
])
def test_sample_objective_rejects_invalid_settings_before_training(option, value):
    from tabjepa.train import train_flow

    config = {"flow_epochs": 1, "flow_sample_joint_weight": 1., option: value}
    with pytest.raises(ValueError, match="flow[_ ]sample"):
        train_flow(None, None, None, torch.device("cpu"), config, None)


@pytest.mark.parametrize("solver", ["euler", "heun"])
def test_differentiable_sampler_matches_inference_and_checkpoint_gradients(solver):
    torch.manual_seed(4)
    flow = ResidualFlow({
        "embedding_dim": 8, "attention_heads": 2, "feedforward_multiplier": 2,
        "dropout": 0.2, "flow_layers": 1, "flow_solver": solver,
    }).eval()
    predicted, queries, memory = (torch.randn(4, 3, 8) for _ in range(3))
    padding = torch.zeros(4, 3, dtype=torch.bool)
    active = torch.tensor([[True, False, True]]).expand(4, -1)
    def draw(method, **kwargs):
        return method(predicted, queries, memory, padding, 3,
                      torch.Generator().manual_seed(8), active, **kwargs)
    inference = draw(flow.sample)
    plain = draw(flow.integrate)
    # Grad/no-grad attention kernels can differ by float32 roundoff.
    torch.testing.assert_close(inference, plain, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(plain[:, 1], predicted[:, 1], rtol=0, atol=0)
    plain.square().sum().backward()
    grads = {name: p.grad.clone() for name, p in flow.named_parameters()}
    flow.zero_grad()
    checkpointed = draw(flow.integrate, checkpoint_velocity=True)
    torch.testing.assert_close(plain, checkpointed, rtol=0, atol=0)
    checkpointed.square().sum().backward()
    for name, parameter in flow.named_parameters():
        torch.testing.assert_close(parameter.grad, grads[name])
