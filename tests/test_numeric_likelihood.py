"""Likelihood/sampler agreement and compatibility for optional numeric objectives."""

import numpy as np
import pandas as pd
import pytest
import torch

from tabjepa.checkpoint import load_checkpoint, save_checkpoint
from tabjepa.data.preprocessing import EncodedTable, TabularPreprocessor
from tabjepa.models.decoders import HeterogeneousDecoder, MixtureLogisticHead
from tabjepa.models.model import RepresentationModel
from tabjepa.models.numeric_bins import NumericOutputBins
from tabjepa.schema import DatasetSchema, FeatureKind, FeatureSpec


def _prep(feature, values):
    return TabularPreprocessor(DatasetSchema("toy", (feature,))).fit(
        pd.DataFrame({feature.name: values})
    )


def _head(prep, *, inflated=False, mixture=True, precision=True, mode=None, boundary="truncate"):
    feature = prep.schema.features[0]
    head = MixtureLogisticHead(
        1,
        1,
        inflated,
        torch.from_numpy(prep.encoded_quantile_knots(feature.name)),
        zero_inflated_likelihood=mode or ("mixture" if mixture else "legacy"),
        output_bins=NumericOutputBins(prep, feature) if precision else None,
        atom_interval=prep.numeric_atom_interval(feature.name)
        if mode == "output_mixture"
        else None,
        boundary=boundary,
    )
    with torch.no_grad():
        head.projection.weight.zero_()
        head.projection.bias.zero_()
    return head


def _decode(prep, values):
    table = EncodedTable(
        values.numpy()[:, None],
        np.zeros((len(values), 1), dtype=np.int64),
        tuple(prep.schema.column_names),
    )
    return prep.inverse_transform(table).iloc[:, 0].to_numpy(dtype=float)


def test_zero_mixture_normalizes_and_matches_sampling():
    prep = _prep(FeatureSpec("n", FeatureKind.COUNT), [0, 1, 2])
    head = _head(prep, inflated=True, precision=False)
    targets = torch.tensor([-1.0, 0.0, 1.0])
    with torch.no_grad():
        probabilities = head.negative_log_likelihood(torch.zeros(3, 1), targets, -1.0).neg().exp()
        draws = head.sample(torch.zeros(40000, 1), -1.0, torch.Generator().manual_seed(17))
    assert probabilities.sum().item() == pytest.approx(1.0, abs=1e-6)
    frequencies = torch.tensor(
        [
            (draws <= -0.5).float().mean(),
            ((draws > -0.5) & (draws <= 0.5)).float().mean(),
            (draws > 0.5).float().mean(),
        ]
    )
    torch.testing.assert_close(probabilities, frequencies, atol=0.008, rtol=0)
    # The old objective stays available, including its known zero-bin omission.
    legacy = _head(prep, inflated=True, mixture=False, precision=False)
    legacy_probabilities = (
        legacy.negative_log_likelihood(torch.zeros(3, 1), targets, -1.0).neg().exp()
    )
    assert legacy_probabilities.sum().item() == pytest.approx(0.882498, abs=1e-6)


@pytest.mark.parametrize("boundary", ["truncate", "reflect"])
@pytest.mark.parametrize("mode", ["mixture", "output_mixture"])
@pytest.mark.parametrize("inflated", [False, True])
def test_count_output_probabilities_normalize_and_match_decoded_samples(inflated, mode, boundary):
    prep = _prep(FeatureSpec("n", FeatureKind.COUNT), [0, 10, 20])
    head = _head(prep, inflated=inflated, mode=mode, boundary=boundary)
    targets = torch.tensor([prep.encoded_numeric_value("n", n) for n in range(21)])
    with torch.no_grad():
        probabilities = head.negative_log_likelihood(torch.zeros(21, 1), targets, -1.0).neg().exp()
        draws = head.sample(torch.zeros(40000, 1), -1.0, torch.Generator().manual_seed(17))
    assert probabilities.sum().item() == pytest.approx(1.0, abs=2e-6)
    decoded = _decode(prep, draws)
    frequencies = torch.tensor([(decoded == n).mean() for n in range(21)]).float()
    torch.testing.assert_close(probabilities, frequencies, atol=0.008, rtol=0)
    lower, upper = head.bin_edges(targets)
    torch.testing.assert_close(upper[:-1], lower[1:])
    assert lower[10].item() == pytest.approx(-0.05, abs=1e-6)
    assert upper[10].item() == pytest.approx(0.05, abs=1e-6)
    if not inflated and boundary == "truncate":
        assert probabilities[10].item() == pytest.approx(0.0540876, abs=1e-5)


@pytest.mark.parametrize(
    "feature,raw",
    [
        (FeatureSpec("n", FeatureKind.COUNT), [0, 10, 20, 20, 20]),
        (FeatureSpec("n", FeatureKind.COUNT, transform="log1p_quantile"), [-20, 0, 10, 20]),
        (FeatureSpec("n", FeatureKind.CONTINUOUS, decimal_places=1), [-2, 0, 1, 3]),
        (
            FeatureSpec("n", FeatureKind.CONTINUOUS, decimal_places=2, transform="log1p_quantile"),
            [-2, 0, 1, 3],
        ),
        (
            FeatureSpec("n", FeatureKind.CONTINUOUS, decimal_places=1, lower=0.23, upper=1.77),
            [0, 0.5, 1, 2],
        ),
        (FeatureSpec("n", FeatureKind.COUNT, lower=2, upper=17), [0, 5, 20]),
        (FeatureSpec("n", FeatureKind.COUNT), [1000, 1000, 1000]),
    ],
)
def test_precision_bins_agree_with_inverse_transform(feature, raw):
    prep = _prep(feature, raw)
    bins = NumericOutputBins(prep, feature)
    # Compare interval membership against the independent NumPy preprocessing path.
    grid = torch.rand(12000, generator=torch.Generator().manual_seed(29)) * 2 - 1
    decoded = _decode(prep, grid)
    targets = grid[::157]
    lower, upper = bins(targets)
    expected_values = _decode(prep, targets)
    for value, lo, hi in zip(expected_values, lower.numpy(), upper.numpy(), strict=True):
        # Avoid the fp32/NumPy rounding ambiguity immediately at bin boundaries.
        away = (np.abs(grid.numpy() - lo) > 3e-6) & (np.abs(grid.numpy() - hi) > 3e-6)
        inside = (grid.numpy() >= lo) & (grid.numpy() <= hi)
        np.testing.assert_array_equal(inside[away], (decoded == value)[away])


@pytest.mark.parametrize("zero_logit", [-100.0, 100.0])
@pytest.mark.parametrize("mean", [-2.0, 2.0])
def test_corrected_likelihood_has_finite_tail_gradients(zero_logit, mean):
    prep = _prep(FeatureSpec("n", FeatureKind.COUNT), [0, 10, 20])
    head = _head(prep, inflated=True)
    with torch.no_grad():
        head.projection.bias.copy_(torch.tensor([0.0, mean, -7.0, zero_logit]))
    targets = torch.tensor([-1.0, 0.0, 1.0])
    loss = head.negative_log_likelihood(torch.ones(3, 1), targets, -1.0)
    assert torch.isfinite(loss).all()
    assert (loss >= -1e-6).all()
    loss.mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in head.parameters())


def test_zero_atom_uses_clipped_output_and_not_encoded_tolerance():
    feature = FeatureSpec("n", FeatureKind.CONTINUOUS, decimal_places=6, lower=0.2)
    prep = _prep(feature, [0, 0.2, 1])
    head = _head(prep, inflated=True)
    with torch.no_grad():
        head.projection.bias[-1] = 100.0
    targets = torch.tensor([prep.encoded_numeric_value("n", n) for n in [0.2, 0.200001]])
    losses = head.negative_log_likelihood(torch.zeros(2, 1), targets, -1.0)
    assert losses[0].item() == pytest.approx(0.0, abs=1e-6)
    assert losses[1] > 90  # The adjacent output must not inherit the zero atom.


def test_narrow_precision_bin_probability_stays_accurate_in_a_logistic_tail():
    prep = _prep(FeatureSpec("n", FeatureKind.CONTINUOUS, decimal_places=6), [0, 1])
    head = _head(prep)
    with torch.no_grad():
        head.projection.bias.copy_(torch.tensor([0.0, 2.0, -7.0]))
    target = torch.tensor([1.0])
    lower, upper = head.bin_edges(target)
    # A float64 reference on the SAME edges isolates cancellation when scaling
    # narrow bins far from the mean, rather than float32 target quantization.
    scale = torch.tensor(-7.0, dtype=torch.float64).exp()
    log_mass = head._log_sigmoid_difference(
        (upper.double() - 2) / scale, (lower.double() - 2) / scale
    )
    log_normalizer = head._log_sigmoid_difference(-1 / scale, -3 / scale)
    expected = log_normalizer - log_mass
    actual = head.negative_log_likelihood(torch.zeros(1, 1), target, -1.0)
    torch.testing.assert_close(actual.double(), expected, atol=2e-4, rtol=0)


def _config(**options):
    return {
        "embedding_dim": 8,
        "context_layers": 1,
        "predictor_layers": 1,
        "attention_heads": 2,
        "feedforward_multiplier": 2,
        "dropout": 0.0,
        "numerical_rbf_bins": 4,
        "continuous_mixture_components": 2,
        **options,
    }


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("mode", ["mixture", "output_mixture"])
def test_options_preserve_initialization_sampling_and_checkpoint_round_trip(
    tmp_path, separate, mode
):
    prep = _prep(
        FeatureSpec("n", FeatureKind.COUNT, decoder="zero_inflated_mixture_logistic"), [0, 10, 20]
    )
    relationship = torch.eye(1)
    torch.manual_seed(17)
    legacy = RepresentationModel(
        prep.schema, prep, relationship, _config(separate_decoder_heads=separate)
    ).eval()
    config = _config(
        numeric_likelihood_bins="output_precision",
        zero_inflated_likelihood=mode,
        clean_reconstruction_weight=0.25,
        separate_decoder_heads=separate,
    )
    torch.manual_seed(17)
    corrected = RepresentationModel(prep.schema, prep, relationship, config).eval()
    assert legacy.state_dict().keys() == corrected.state_dict().keys()
    for key, value in legacy.state_dict().items():
        assert torch.equal(value, corrected.state_dict()[key])
    # Exercise the new objective through shared predictor/EMA/clean heads.
    values = torch.tensor([[-1.0], [0.0], [1.0]])
    states = torch.zeros_like(values, dtype=torch.long)
    losses = corrected.representation_losses(values, states, torch.ones_like(states).bool())
    sum(losses.values()).backward()
    assert all(torch.isfinite(p.grad).all() for p in corrected.parameters() if p.grad is not None)
    path = save_checkpoint(
        tmp_path / "corrected.pt", corrected, prep, relationship.numpy(), {"model": config}
    )
    restored, _, restored_config = load_checkpoint(path, torch.device("cpu"))
    assert restored_config["model"] == config
    torch.testing.assert_close(
        corrected.jepa.online_tokenizer.state_dict(), restored.online_tokenizer.state_dict()
    )
    torch.testing.assert_close(
        corrected.jepa.predictor.state_dict(), restored.predictor.state_dict()
    )
    assert not any("output_bins" in key for key in restored.state_dict())


def test_unspecified_precision_retains_quantile_bins_and_options_are_validated():
    prep = _prep(FeatureSpec("n", FeatureKind.CONTINUOUS), [0.0, 1.0, 2.0])
    decoder = HeterogeneousDecoder(
        prep.schema,
        prep,
        _config(
            numeric_likelihood_bins="output_precision",
            zero_inflated_likelihood="mixture",
        ),
    )
    assert decoder.value_heads[0].output_bins is None
    for key in ("numeric_likelihood_bins", "zero_inflated_likelihood"):
        with pytest.raises(ValueError, match=key):
            HeterogeneousDecoder(prep.schema, prep, _config(**{key: "typo"}))


@pytest.mark.parametrize(
    "raw,transform,lower,upper",
    [
        ([0.0, 1.0, 2.0], "quantile", 0.0, None),
        ([-2.0, 0.0, 1.0], "log1p_quantile", None, None),
        ([0.0, 1.0, 2.0], "quantile", 0.25, None),
        ([-2.0, -1.0, 0.0, 0.0, 0.0], "quantile", None, None),
        ([-2.0, -1.0, 0.0], "quantile", None, -0.25),
        ([0.0, 0.0, 0.0], "quantile", 0.0, None),
        ([0.0, 0.0, 0.0], "quantile", 0.0, 0.0),
    ],
)
def test_output_mixture_matches_exact_continuous_atom(raw, transform, lower, upper):
    feature = FeatureSpec(
        "n", FeatureKind.CONTINUOUS, transform=transform, lower=lower, upper=upper
    )
    prep = _prep(feature, raw)
    head = _head(prep, inflated=True, precision=False, mode="output_mixture")
    zero = prep.encoded_numeric_value("n", 0.0)
    target = torch.tensor([zero])
    probabilities = head.negative_log_likelihood(torch.zeros(1, 1), target, zero).neg().exp()
    draws = head.sample(torch.zeros(40000, 1), zero, torch.Generator().manual_seed(17))
    decoded = _decode(prep, draws.detach())
    atom_output = _decode(prep, target)[0]
    assert probabilities.item() == pytest.approx((decoded == atom_output).mean(), abs=0.008)
    (-probabilities.log()).backward()
    assert all(torch.isfinite(p.grad).all() for p in head.parameters())


@pytest.mark.parametrize("zero_logit", [-100.0, 0.0, 100.0])
def test_continuous_atom_preserves_small_positives_and_finite_gradients(zero_logit):
    prep = _prep(FeatureSpec("n", FeatureKind.CONTINUOUS, lower=0.0), [0.0, 1.0, 2.0])
    head = _head(prep, inflated=True, precision=False, mode="output_mixture")
    with torch.no_grad():
        head.projection.bias[-1] = zero_logit
    targets = torch.tensor([-1.0, -1.0 + 2e-7, 0.0])
    loss = head.negative_log_likelihood(torch.zeros(3, 1), targets, -1.0)
    assert loss[0].item() == pytest.approx(
        torch.nn.functional.softplus(torch.tensor(-zero_logit)).item(), abs=1e-6
    )
    if zero_logit == 100:
        assert (loss[1:] > 90).all()
    loss.mean().backward()
    assert torch.isfinite(loss).all()
    assert all(torch.isfinite(p.grad).all() for p in head.parameters())


def test_output_mixture_requires_fitted_atom_geometry():
    with pytest.raises(ValueError, match="atom_interval"):
        MixtureLogisticHead(
            1, 1, True, torch.tensor([-1.0, 1.0]), zero_inflated_likelihood="output_mixture"
        )


def _shifted_head(boundary, log_scale=-4.6):
    """Component mean = the input feature, so a batch of means can be scripted."""

    prep = _prep(
        FeatureSpec("x", FeatureKind.CONTINUOUS, decimal_places=4),
        list(np.linspace(-5.0, 5.0, 2000)),
    )
    head = MixtureLogisticHead(
        1,
        1,
        False,
        torch.from_numpy(prep.encoded_quantile_knots("x")),
        boundary=boundary,
    )
    with torch.no_grad():
        head.projection.weight.copy_(torch.tensor([[0.0], [1.0], [0.0]]))
        head.projection.bias.copy_(torch.tensor([0.0, 0.0, log_scale]))
    return head


@pytest.mark.parametrize("boundary", ["truncate", "reflect"])
@pytest.mark.parametrize("mean", [1.03, 0.97, -1.2, 0.0, 0.5])
def test_boundary_likelihood_normalizes_and_matches_its_sampler(boundary, mean):
    """Whatever happens to mass outside [-1, 1], the scored distribution must be a
    proper one over the encoded range and the sampler must draw exactly it."""

    head = _shifted_head(boundary, log_scale=-3.0)
    edges = torch.linspace(-1.0, 1.0, 41)
    centers = 0.5 * (edges[:-1] + edges[1:])
    with torch.no_grad():
        means = torch.full((40, 1), mean)
        log_probability = head._component_log_probability(centers, means, torch.full((40, 1), -3.0))
        # Bins from the knot grid are tiny here; rebuild probabilities on the coarse
        # tiling by integrating the head's own interval mass, which is what the
        # sampler must reproduce.
        lower, upper = edges[:-1], edges[1:]
        inverse_scale = torch.exp(torch.tensor(3.0))
        span = head.REFLECTION_RANGE if boundary == "reflect" else 1.0

        def interval(lo, hi):
            return head._log_sigmoid_difference(
                (hi - mean) * inverse_scale, (lo - mean) * inverse_scale
            ).exp()

        mass = interval(lower, upper)
        if boundary == "reflect":
            mass = mass + interval(2.0 - upper, 2.0 - lower) + interval(-2.0 - upper, -2.0 - lower)
        probabilities = mass / interval(torch.tensor(-span), torch.tensor(span))
        assert probabilities.sum().item() == pytest.approx(1.0, abs=1e-5)
        assert torch.isfinite(log_probability).all()

        draws = head.sample(torch.full((200_000, 1), mean), 0.0, torch.Generator().manual_seed(3))
    assert draws.min() >= -1.0 and draws.max() <= 1.0
    frequencies = torch.histc(draws, bins=40, min=-1.0, max=1.0) / draws.numel()
    torch.testing.assert_close(frequencies, probabilities, atol=0.004, rtol=0)


def test_reflecting_the_boundary_removes_the_edge_pile_truncation_creates():
    """The mechanism behind run 20260917's outer-bin pile, reproduced and fixed.

    Truth is uniform on the encoded axis; the decoder's component mean is the truth
    plus per-cell perturbations (sigma 0.05, between Adult's ~0.04 and creditcard's
    ~0.1) with a sharp scale. Truncating a component pushed past an edge piles it on
    the edge: the outer 1/256 bins are overpopulated and the
    shoulders lose the same mass. Folding it back is exact for a uniform marginal --
    the outer-bin ratio returns to one and so does the shoulder.
    """

    generator = torch.Generator().manual_seed(11)
    rows = 400_000
    truth = torch.rand(rows, generator=generator) * 2.0 - 1.0
    means = truth + 0.05 * torch.randn(rows, generator=generator)
    outer = 1.0 - 2.0 / 256.0
    real_outer = (truth.abs() > outer).float().mean()
    real_shoulder = ((truth.abs() > 0.9) & (truth.abs() <= outer)).float().mean()
    ratios = {}
    for boundary in ("truncate", "reflect"):
        head = _shifted_head(boundary)
        with torch.no_grad():
            draws = head.sample(means.unsqueeze(-1), 0.0, torch.Generator().manual_seed(5))
        ratios[boundary] = (
            ((draws.abs() > outer).float().mean() / real_outer).item(),
            (((draws.abs() > 0.9) & (draws.abs() <= outer)).float().mean() / real_shoulder).item(),
        )
    truncate_outer, truncate_shoulder = ratios["truncate"]
    reflect_outer, reflect_shoulder = ratios["reflect"]
    # Check the current stable sampler against the truncated logistic's exact
    # interval mass. The old >2.5 assertion predated log-space sampling and counted
    # its saturated-CDF roundoff pile as well as genuine truncation bias.
    head = _shifted_head("truncate")
    with torch.no_grad():
        _, mu, log_scale = head.distribution_parameters(means[:, None])
        mu, scale = mu.double().squeeze(-1), log_scale.double().exp().squeeze(-1)

        def log_mass(low, high):
            lower, upper = (low - mu) / scale, (high - mu) / scale
            return (
                torch.nn.functional.logsigmoid(upper)
                + torch.nn.functional.logsigmoid(-lower)
                + torch.log(-torch.expm1(lower - upper))
            )

        support = log_mass(-1.0, 1.0)
        expected_outer = (
            (log_mass(-1.0, -outer) - support).exp() + (log_mass(outer, 1.0) - support).exp()
        ).mean() / real_outer
    assert truncate_outer == pytest.approx(float(expected_outer), rel=0.06)
    assert truncate_outer > 1.5 and truncate_shoulder < 0.99
    assert reflect_outer == pytest.approx(1.0, abs=0.08)
    assert reflect_shoulder == pytest.approx(1.0, abs=0.05)


def test_numeric_boundary_is_read_from_the_model_config_and_defaults_to_truncate():
    schema = DatasetSchema(
        "toy",
        (
            FeatureSpec("x", FeatureKind.CONTINUOUS),
            FeatureSpec("c", FeatureKind.CATEGORICAL, categories=("a", "b")),
        ),
    )
    prep = TabularPreprocessor(schema).fit(
        pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "c": list("abab")})
    )
    config = {"embedding_dim": 4, "continuous_mixture_components": 2}
    assert HeterogeneousDecoder(schema, prep, config).value_heads[0].boundary == "truncate"
    reflected = HeterogeneousDecoder(schema, prep, {**config, "numeric_boundary": "reflect"})
    assert reflected.value_heads[0].boundary == "reflect"
    with pytest.raises(ValueError, match="numeric_boundary"):
        HeterogeneousDecoder(schema, prep, {**config, "numeric_boundary": "clamp"})
    with pytest.raises(ValueError, match="boundary"):
        MixtureLogisticHead(4, 2, False, torch.tensor([-1.0, 1.0]), boundary="fold")


def _atom_prep(atom_runs=True):
    values = np.concatenate(
        [
            np.full(460, 40),
            np.full(90, 50),
            [51],
            np.full(3, 52),
            np.full(40, 60),
            np.arange(1, 100),
            np.arange(1, 100, 3),
        ]
    )
    feature = FeatureSpec("hours", FeatureKind.COUNT)
    return TabularPreprocessor(DatasetSchema("toy", (feature,)), atom_runs=atom_runs).fit(
        pd.DataFrame({"hours": values})
    )


def _atom_head(prep, boundary, mean, log_scale, precision=False):
    head = MixtureLogisticHead(
        1,
        1,
        False,
        torch.from_numpy(prep.encoded_quantile_knots("hours")),
        boundary=boundary,
        output_bins=NumericOutputBins(prep, prep.schema.features[0]) if precision else None,
        atom_runs=tuple(torch.from_numpy(edge) for edge in prep.encoded_atom_runs("hours")),
    )
    with torch.no_grad():
        head.projection.weight.zero_()
        head.projection.bias.copy_(torch.tensor([0.0, mean, log_scale]))
    return head


@pytest.mark.parametrize("precision", [False, True])
@pytest.mark.parametrize("boundary", ["truncate", "reflect"])
@pytest.mark.parametrize("tie", [40, 50, 60])
def test_atom_run_is_the_likelihood_bin_and_matches_decoded_samples(boundary, tie, precision):
    """With atom runs the probability the head assigns to a tied value matches the
    share of its draws that *decode* to that value; legacy knots credit the tie
    with mass that decodes to its right-hand neighbours.

    Quantile bins credit exactly the run. Rounding can add a sliver on either side
    where a non-atom neighbour is interpolated (50's neighbour 51 here), so the
    decoded share may exceed the bin by that sliver; output-precision bins include
    it and agree exactly.
    """

    prep = _atom_prep()
    target = torch.tensor([prep.encoded_numeric_value("hours", tie)])
    lower, upper = prep.encoded_atom_runs("hours")
    run = int(np.flatnonzero((lower < target.item()) & (target.item() < upper))[0])
    for mean, log_scale in [(target.item(), -3.0), (target.item() + 0.05, -2.5)]:
        head = _atom_head(prep, boundary, mean, log_scale, precision)
        edges = head.bin_edges(target)
        if precision:
            assert edges[0].item() <= lower[run] + 1e-6 and edges[1].item() >= upper[run] - 1e-6
        else:
            assert edges[0].item() == pytest.approx(lower[run], abs=1e-6)
            assert edges[1].item() == pytest.approx(upper[run], abs=1e-6)
        with torch.no_grad():
            probability = head.negative_log_likelihood(torch.zeros(1, 1), target, -1.0).neg().exp()
            draws = head.sample(torch.zeros(40000, 1), -1.0, torch.Generator().manual_seed(17))
        frequency = (_decode(prep, draws) == tie).mean()
        if precision:
            assert probability.item() == pytest.approx(frequency, abs=0.008)
        else:
            assert -0.008 < frequency - probability.item() < 0.02

    if tie != 40 or precision:
        return
    # The 40 tie's legacy run interpolates 40 -> 41 -> 42 (see the preprocessing test).
    legacy = _atom_prep(atom_runs=False)
    head = MixtureLogisticHead(
        1,
        1,
        False,
        torch.from_numpy(legacy.encoded_quantile_knots("hours")),
        boundary=boundary,
    )
    legacy_target = torch.tensor([legacy.encoded_numeric_value("hours", tie)])
    with torch.no_grad():
        head.projection.weight.zero_()
        head.projection.bias.copy_(torch.tensor([0.0, legacy_target.item() + 0.05, -2.5]))
        probability = (
            head.negative_log_likelihood(torch.zeros(1, 1), legacy_target, -1.0).neg().exp()
        )
        draws = head.sample(torch.zeros(40000, 1), -1.0, torch.Generator().manual_seed(17))
    assert (_decode(legacy, draws) == tie).mean() < probability.item() - 0.05


def test_decoder_heads_receive_atom_runs_and_legacy_heads_have_none():
    prep = _atom_prep()
    model_config = {"embedding_dim": 4, "continuous_mixture_components": 2}
    head = HeterogeneousDecoder(prep.schema, prep, model_config).value_heads[0]
    lower, upper = prep.encoded_atom_runs("hours")
    assert lower.size >= 4
    torch.testing.assert_close(head.atom_run_lower, torch.from_numpy(lower).float())
    torch.testing.assert_close(head.atom_run_upper, torch.from_numpy(upper).float())
    assert "atom_run_lower" not in head.state_dict()
    legacy = HeterogeneousDecoder(prep.schema, _atom_prep(False), model_config).value_heads[0]
    assert legacy.atom_run_lower.numel() == 0


def test_output_mixture_atom_interval_covers_an_unrounded_atom_run():
    """A continuous zero atom without declared precision used to have a zero-width
    preimage; with atom runs its preimage is the whole run."""

    values = np.concatenate([np.zeros(300), np.linspace(0.01, 5.0, 700)])
    feature = FeatureSpec("x", FeatureKind.CONTINUOUS, lower=0.0)
    prep = TabularPreprocessor(DatasetSchema("toy", (feature,)), atom_runs=True).fit(
        pd.DataFrame({"x": values})
    )
    lower, upper = prep.numeric_atom_interval("x")
    assert lower == -1.0
    assert upper == pytest.approx(2 * 0.3 - 1, abs=1e-9)
    zero = prep.encoded_numeric_value("x", 0.0)
    assert lower < zero < upper


def test_light_value_on_a_run_edge_does_not_claim_the_tie():
    """0.1 + 0.2 encodes just past the 0.3 run and rounds onto its edge in float32.
    Its smoothing bin must stay on its own side of the run."""

    generator = np.random.default_rng(0)
    values = np.concatenate([np.full(2000, 0.3), [0.1 + 0.2] * 3, generator.uniform(0, 1, 8000)])
    feature = FeatureSpec("x", FeatureKind.CONTINUOUS)
    prep = TabularPreprocessor(DatasetSchema("toy", (feature,)), atom_runs=True).fit(
        pd.DataFrame({"x": values})
    )
    head = MixtureLogisticHead(
        1,
        1,
        False,
        torch.from_numpy(prep.encoded_quantile_knots("x")),
        atom_runs=tuple(torch.from_numpy(edge) for edge in prep.encoded_atom_runs("x")),
    )
    lower_runs, upper_runs = (
        torch.from_numpy(edge).float() for edge in prep.encoded_atom_runs("x")
    )
    tie = torch.tensor([prep.encoded_numeric_value("x", 0.3)], dtype=torch.float32)
    light = torch.tensor([prep.encoded_numeric_value("x", 0.1 + 0.2)], dtype=torch.float32)
    assert light.item() >= upper_runs[0].item()
    tie_lower, tie_upper = head.bin_edges(tie)
    light_lower, light_upper = head.bin_edges(light)
    assert tie_lower.item() == pytest.approx(lower_runs[0].item())
    assert tie_upper.item() == pytest.approx(upper_runs[0].item())
    assert light_lower.item() >= tie_upper.item() - 1e-7
    assert light_upper.item() > light_lower.item()


@pytest.mark.parametrize("boundary", ["truncate", "reflect"])
def test_a_draw_inside_an_atom_run_is_returned_at_the_run_centre(boundary):
    """Training shows the tokenizer a tied value only at the centre of its run, so a
    sampled cell that is fed back as context has to sit there too.

    The component here is deliberately off-centre and wide, so raw draws for the 40
    tie land all over its run. Canonical draws must (a) decode to exactly what the
    raw draws decode to, and (b) for every tied value, equal the encoding the
    preprocessor gives that value -- ``encode(decode(x)) == x``.
    """

    prep = _atom_prep()
    lower, upper = prep.encoded_atom_runs("hours")
    centre40 = prep.encoded_numeric_value("hours", 40)
    head = _atom_head(prep, boundary, centre40 + 0.3, -1.5)
    raw_head = MixtureLogisticHead(
        1,
        1,
        False,
        torch.from_numpy(prep.encoded_quantile_knots("hours")),
        boundary=boundary,
    )
    raw_head.load_state_dict(head.state_dict())
    with torch.no_grad():
        draws = head.sample(torch.zeros(20000, 1), -1.0, torch.Generator().manual_seed(3))
        raw = raw_head.sample(torch.zeros(20000, 1), -1.0, torch.Generator().manual_seed(3))
    decoded = _decode(prep, draws)
    np.testing.assert_array_equal(decoded, _decode(prep, raw))

    in_run = ((raw.numpy()[:, None] >= lower) & (raw.numpy()[:, None] <= upper)).any(axis=1)
    off_centre = in_run & (np.abs(raw.numpy() - draws.numpy()) > 1e-4)
    assert off_centre.mean() > 0.3  # The fixture really does scatter draws inside runs.
    assert np.array_equal(draws.numpy()[~in_run], raw.numpy()[~in_run])
    reencoded = prep.transform(pd.DataFrame({"hours": decoded})).values[:, 0]
    np.testing.assert_allclose(draws.numpy()[in_run], reencoded[in_run], atol=1e-6)
    # Idempotent, and a no-op for a head fitted without atom runs.
    torch.testing.assert_close(head.canonical(draws), draws)
    assert raw_head.canonical(raw) is raw


def test_zero_inflated_logistic_zeros_share_the_atom_encoding():
    """``output_mixture`` lets the logistic branch explain zeros, and it does: with the
    explicit atom switched off, every zero is still returned at the zero run's centre,
    i.e. at ``zero_value`` -- the only encoding of zero the tokenizer is trained on."""

    values = np.concatenate([np.zeros(700), np.linspace(0.01, 5.0, 300)])
    feature = FeatureSpec(
        "x", FeatureKind.CONTINUOUS, lower=0.0, decoder="zero_inflated_mixture_logistic"
    )
    prep = TabularPreprocessor(DatasetSchema("toy", (feature,)), atom_runs=True).fit(
        pd.DataFrame({"x": values})
    )
    zero_value = prep.encoded_numeric_value("x", 0.0)
    head = MixtureLogisticHead(
        1,
        1,
        True,
        torch.from_numpy(prep.encoded_quantile_knots("x")),
        zero_inflated_likelihood="output_mixture",
        boundary="reflect",
        atom_interval=prep.numeric_atom_interval("x"),
        atom_runs=tuple(torch.from_numpy(edge) for edge in prep.encoded_atom_runs("x")),
    )
    with torch.no_grad():
        head.projection.weight.zero_()
        # One broad component near the run's upper edge; zero logit -20 (atom unused).
        head.projection.bias.copy_(torch.tensor([0.0, 0.2, -1.0, -20.0]))
        draws = head.sample(torch.zeros(20000, 1), zero_value, torch.Generator().manual_seed(5))
    zeros = _decode(prep, draws) == 0.0
    assert 0.2 < zeros.mean() < 0.9
    np.testing.assert_allclose(draws.numpy()[zeros], zero_value, atol=1e-6)
