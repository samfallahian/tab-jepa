"""Type-specific likelihood heads and sampling."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.device import random_categorical, random_uniform
from tabjepa.models.numeric_bins import NumericOutputBins
from tabjepa.schema import DatasetSchema, ValueState


def _forbidden_logit(logits: torch.Tensor) -> float:
    """The value used to exclude a category from a softmax.

    ``-inf`` works in fp32 and is a liability everywhere else: under bf16/AMP an all-
    ``-inf`` row produces NaN rather than a uniform distribution, and any arithmetic on
    the filled entries propagates. The smallest finite value of the dtype excludes the
    category just as effectively -- ``exp`` of it underflows to zero.
    """

    return float(torch.finfo(logits.dtype).min)


class MixtureLogisticHead(nn.Module):
    """A mixture of logistics, discretized and truncated to the encoded range.

    The head used to evaluate a *continuous* density at the target point. Two
    things went wrong with that. A density has no lower bound, so numeric columns
    could contribute arbitrarily negative loss and cancel the strictly positive
    cross-entropy of every categorical column, making the aggregate ``decode``
    number uninformative and weakening the categorical gradient. And a continuous
    density cannot represent a point mass, while the encoded axis is full of them:
    the quantile transform maps every tied raw value to a single encoded point, so
    Adult's ``hours-per-week`` has 46.7% of its mass on one coordinate and
    ``capital-gain`` has a top-coded spike at 99999. Every run reproduced only
    ~27% of the 40-hour spike, invariant to training length and to the number of
    flow steps.

    The legacy objective integrates over a smoothing bin, PixelCNN++ style.
    That bin comes from the fitted quantile grid
    (``TabularPreprocessor.encoded_quantile_knots``): consecutive knots are one
    quantile step apart in the interior, so a bin is narrow in the smooth interior
    and, at a tied value, as wide as the encoded extent of the tie. A mixture
    component can then put a genuine 0.467 of its mass on the 40-hour bin --
    fitting this likelihood to the real column recovers 0.4619 against an
    empirical 0.4673. In the two tails the grid is dyadically finer (see
    ``TabularPreprocessor.tail_probabilities``), so the outermost bins no longer
    span the whole tail; ``bin_edges`` makes no uniform-spacing assumption.

    Optional output-precision bins instead match the rounded/clipped numeric
    outputs of inverse preprocessing. Optional mixture zero inflation includes
    the logistic mass in the zero bin as well as the explicit zero atom.

    The result is a *probability*, so the loss is bounded below by zero and is
    directly comparable to a categorical cross-entropy in nats. It is also
    normalized by the mass the logistic places inside ``[-1, 1]``, matching the
    truncated sampler below -- otherwise the model is trained to want probability
    outside the range it is allowed to sample from.
    """

    MINIMUM_BIN_WIDTH = 1e-6
    # Under ``reflect`` the logistic lives on ``[-3, 3]`` and is folded once at each
    # edge of the encoded range, so every point of ``[-1, 1]`` has exactly three
    # preimages: itself and one reflection through each boundary.
    REFLECTION_RANGE = 3.0

    def __init__(
        self,
        embedding_dim: int,
        components: int,
        zero_inflated: bool,
        quantile_knots: torch.Tensor,
        *,
        zero_inflated_likelihood: str = "legacy",
        output_bins: NumericOutputBins | None = None,
        atom_interval: tuple[float, float] | None = None,
        boundary: str = "truncate",
        atom_runs: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        """``boundary`` decides what happens to logistic mass outside ``[-1, 1]``.

        ``truncate`` (the original behaviour) renormalizes the mixture inside the
        range. That is the right thing to do for a *calibrated* component, but it is
        one-sided when the component is *shifted*: a sharp component whose mean the
        flow's per-cell error has pushed to 1.03 has essentially all of its truncated
        mass within a scale or two of 1.0, whereas the shoulder value it came from was
        at 0.97. Interior shifts are symmetric and average out; edge shifts pile up.
        Run 20260917-193720 showed exactly this on every numeric column: 2-6x the real
        mass in the outer 1/256 bins, 63-82% of the real mass in the shoulders, and a
        gradient-boosted real-vs-synthetic detector at AUC 0.77-0.97 while the linear
        one read ~0.53. A numpy replay of the mechanism -- uniform truth, component
        mean = truth + N(0, sigma), sharp scale -- reproduces the measured ratios:
        2.7x at sigma 0.04 (Adult's), 5.6x with shoulders at 0.77 at sigma 0.1
        (creditcard's).

        ``reflect`` folds the mass back instead: a component at 1.03 draws at ~0.97,
        where it belongs. For a uniform marginal this is exact -- fold(U ⊛ noise) is U
        again for any symmetric noise narrower than the range -- so the flow's per-cell
        error cannot distort the encoded marginal at all, only its position. The
        likelihood is changed to match (sum over the three preimages of a bin, divided by
        the mass on ``[-3, 3]``), so training and sampling still agree exactly. A genuine
        point mass at an edge (a top-coded maximum, a zero atom) is still representable:
        a sharp component centred *on* the edge folds onto itself.
        """

        super().__init__()
        if boundary not in {"truncate", "reflect"}:
            raise ValueError("boundary must be 'truncate' or 'reflect'")
        self.boundary = boundary
        self.components = components
        self.zero_inflated = zero_inflated
        if zero_inflated_likelihood not in {"legacy", "mixture", "output_mixture"}:
            raise ValueError("zero_inflated_likelihood must be 'legacy', 'mixture' or 'output_mixture'")
        if zero_inflated and zero_inflated_likelihood == "output_mixture" and atom_interval is None:
            raise ValueError("output_mixture requires the fitted atom_interval")
        self.zero_inflated_likelihood = zero_inflated_likelihood
        self.output_bins = output_bins
        self.atom_interval = atom_interval
        output_count = components * 3 + (1 if zero_inflated else 0)
        self.projection = nn.Linear(embedding_dim, output_count)
        knots = torch.as_tensor(quantile_knots, dtype=torch.float32).flatten()
        if knots.numel() < 2:
            raise ValueError("a numeric head requires at least two quantile knots")
        # Non-persistent: the knots come from the fitted preprocessor, which is
        # already stored in the checkpoint, so keeping them out of the state dict
        # leaves checkpoints written before this change loadable.
        self.register_buffer("quantile_knots", knots, persistent=False)
        # Atom runs (``TabularPreprocessor.encoded_atom_runs``): encoded intervals
        # that decode to a single tied value. Non-persistent for the same reason as
        # the knots; empty for preprocessors fitted without atom runs, which leaves
        # ``bin_edges`` exactly as it was.
        run_lower, run_upper = (
            (torch.as_tensor(atom_runs[0]), torch.as_tensor(atom_runs[1]))
            if atom_runs is not None else (torch.zeros(0), torch.zeros(0))
        )
        self.register_buffer("atom_run_lower", run_lower.float().flatten(), persistent=False)
        self.register_buffer("atom_run_upper", run_upper.float().flatten(), persistent=False)

    def bin_edges(self, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Output-precision bins when enabled, otherwise legacy quantile smoothing.

        Edges are the *midpoints* between the target and the nearest distinct knot on
        either side, which makes the bins of consecutive knots tile the axis without
        overlapping. That matters more than it looks: a symmetric bin one full step
        wide would, at a tied value, reach back across the values below it, and a
        broad mixture component could then cover the tie's bin and its neighbours at
        once. Matching the tie's probability mass has to be the *only* way to explain
        tied rows, or the head has no reason to place a spike -- which is the defect
        being fixed.

        A tied raw value encodes exactly onto its knot, so its bin runs half a step
        up and half a step back. A value interpolated between two knots gets the
        midpoints to those knots, i.e. the quantile grid's resolution acts as a floor
        on how sharp the density is allowed to look. Both edges stay inside
        ``[-1, 1]`` by construction, which is what bounds the bin probability by one.
        """

        if self.output_bins is not None:
            return self.output_bins(target)
        knots = self.quantile_knots
        upper_index = torch.searchsorted(
            knots, target.detach().contiguous(), right=True
        ).clamp(1, knots.numel() - 1)
        # ``target`` sits in ``[knots[upper_index - 1], knots[upper_index])``. When it
        # sits exactly on the lower knot -- every tied value does -- the knot below it
        # is one further back.
        on_knot = target <= knots[upper_index - 1]
        lower_index = torch.where(on_knot, (upper_index - 2).clamp_min(0), upper_index - 1)
        lower = 0.5 * (target + knots[lower_index])
        upper = 0.5 * (target + knots[upper_index])
        # The last knot is *not* always 1.0: when a column's maximum is a tied value
        # (capital-gain's top-coded 99999, education-num's 16) the knot sits at the
        # lowest quantile of that tie. Everything above it inverse-transforms to the
        # same raw value, so the top bin runs to the end of the range -- otherwise
        # that mass belongs to no bin at all.
        upper = torch.where(target >= knots[-1], torch.ones_like(upper), upper)
        if self.atom_run_lower.numel():
            # A tied value encodes at the centre of its atom run and the whole run
            # decodes to it, so the run is its bin: exactly the encoded preimage of
            # the output, with no midpoint smoothing to leak into or out of it.
            runs_lower, runs_upper = self.atom_run_lower, self.atom_run_upper
            point = target.detach().contiguous()
            count = runs_lower.numel()
            run = (torch.searchsorted(runs_lower, point, right=True) - 1).clamp_min(0)
            inside = (target > runs_lower[run]) & (target < runs_upper[run])
            # Any other target keeps its smoothing bin, but clipped to the gap between
            # the neighbouring runs: a light value just past a tie can round onto the
            # run's edge in float32, and its midpoint bin must not claim the tie.
            below = torch.searchsorted(runs_upper, point, right=True) - 1
            above = torch.searchsorted(runs_lower, point, right=False)
            has_below, has_above = below >= 0, above < count
            lower = torch.where(
                has_below, torch.maximum(lower, runs_upper[below.clamp(0, count - 1)]), lower
            )
            upper = torch.where(
                has_above, torch.minimum(upper, runs_lower[above.clamp(0, count - 1)]), upper
            )
            lower = torch.where(inside, runs_lower[run], lower)
            upper = torch.where(inside, runs_upper[run], upper)
        half = 0.5 * (upper - lower).clamp_min(self.MINIMUM_BIN_WIDTH)
        center = 0.5 * (lower + upper)
        return (center - half).clamp(min=-1.0), (center + half).clamp(max=1.0)

    @staticmethod
    def _log_sigmoid_difference(
        upper: torch.Tensor, lower: torch.Tensor, gap: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``log(sigmoid(upper) - sigmoid(lower))`` for ``upper >= lower``, stably.

        Uses the identity ``s(u) - s(l) = s(u) * s(-l) * (1 - exp(-(u - l)))``, so no
        two saturated sigmoids are ever subtracted from one another.
        """

        gap = (upper - lower if gap is None else gap).clamp_min(1e-12)
        return (
            F.logsigmoid(upper)
            + F.logsigmoid(-lower)
            + torch.log((-torch.expm1(-gap)).clamp_min(1e-12))
        )

    def _component_log_probability(
        self,
        target: torch.Tensor,
        means: torch.Tensor,
        log_scales: torch.Tensor,
    ) -> torch.Tensor:
        lower, upper = self.bin_edges(target)
        exact_atom = self.zero_inflated and self.zero_inflated_likelihood == "output_mixture"
        if exact_atom:
            assert self.atom_interval is not None
            atom_lower, atom_upper = self.atom_interval
            is_atom = (target >= atom_lower) & (target <= atom_upper)
            # Smoothed nonzero bins must not claim mass that decodes to the
            # atom. A target lies on one side of the monotone atom preimage.
            lower = torch.where(target > atom_upper, lower.clamp_min(atom_upper), lower)
            upper = torch.where(target < atom_lower, upper.clamp_max(atom_lower), upper)
            lower = torch.where(is_atom, torch.full_like(lower, atom_lower), lower)
            upper = torch.where(is_atom, torch.full_like(upper, atom_upper), upper)
        inverse_scale = torch.exp(-log_scales)
        # Precision bins can be much narrower than a quantile step. Compute their
        # width before subtracting a far-away mean to avoid losing it to
        # cancellation in saturated logistic tails.
        gap = (
            (upper - lower).unsqueeze(-1) * inverse_scale
            if self.output_bins is not None or exact_atom else None
        )

        def interval_log_mass(low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
            return self._log_sigmoid_difference(
                (high.unsqueeze(-1) - means) * inverse_scale,
                (low.unsqueeze(-1) - means) * inverse_scale,
                gap=gap,
            )

        if self.boundary == "reflect":
            # A bin's mass is its own plus that of its two mirror images, one through
            # each edge: [l, u] -> [2 - u, 2 - l] and [-2 - u, -2 - l]. The images tile
            # [-3, 3] exactly once as the bins tile [-1, 1], so dividing by the mass on
            # [-3, 3] makes this a proper distribution over the encoded range, and the
            # sampler below (draw on [-3, 3], fold once) realizes precisely it.
            bin_log_probability = torch.logsumexp(
                torch.stack(
                    (
                        interval_log_mass(lower, upper),
                        interval_log_mass(2.0 - upper, 2.0 - lower),
                        interval_log_mass(-2.0 - upper, -2.0 - lower),
                    )
                ),
                dim=0,
            )
            span = self.REFLECTION_RANGE
        else:
            bin_log_probability = interval_log_mass(lower, upper)
            span = 1.0
        support_log_mass = self._log_sigmoid_difference(
            (span - means) * inverse_scale,
            (-span - means) * inverse_scale,
        )
        log_probability = bin_log_probability - support_log_mass
        if exact_atom:
            # A continuous point has exactly zero logistic mass, not the
            # numerical width floor used to keep log differences well behaved.
            log_probability = log_probability.masked_fill(
                (upper <= lower).unsqueeze(-1), float("-inf")
            )
        return log_probability

    def distribution_parameters(self, hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
        raw = self.projection(hidden)
        mixture_raw = raw[..., : self.components * 3]
        logits, means, log_scales = mixture_raw.chunk(3, dim=-1)
        log_scales = log_scales.clamp(min=-7.0, max=3.0)
        if self.zero_inflated:
            return logits, means, log_scales, raw[..., -1]
        return logits, means, log_scales

    def negative_log_likelihood(
        self,
        hidden: torch.Tensor,
        target: torch.Tensor,
        zero_value: float,
    ) -> torch.Tensor:
        parameters = self.distribution_parameters(hidden)
        logits, means, log_scales = parameters[:3]
        components = self._component_log_probability(target, means, log_scales)
        if self.zero_inflated and self.zero_inflated_likelihood == "output_mixture":
            # logsumexp of all -inf has undefined gradients. Substitute finite
            # operands on empty intervals, then restore their exact zero mass.
            empty = torch.isneginf(components).all(dim=-1)
            components = torch.where(empty.unsqueeze(-1), torch.zeros_like(components), components)
            binned_log_probability = torch.logsumexp(
                F.log_softmax(logits, dim=-1) + components, dim=-1,
            ).masked_fill(empty, float("-inf"))
        else:
            binned_log_probability = torch.logsumexp(
                F.log_softmax(logits, dim=-1) + components, dim=-1,
            )
        if not self.zero_inflated:
            return -binned_log_probability
        zero_logits = parameters[3]
        is_zero = torch.isclose(
            target,
            torch.as_tensor(zero_value, device=target.device, dtype=target.dtype),
            atol=1e-5,
        )
        zero_log_prob = -F.softplus(-zero_logits)
        nonzero_log_prob = -F.softplus(zero_logits) + binned_log_probability
        if self.zero_inflated_likelihood == "output_mixture":
            assert self.atom_interval is not None
            lower, upper = self.atom_interval
            is_zero = (target >= lower) & (target <= upper)
            zero_log_prob = torch.logaddexp(zero_log_prob, nonzero_log_prob)
        elif self.zero_inflated_likelihood == "mixture":
            # The logistic branch can land in the zero bin too. For precision
            # bins, compare decoded outputs: clipping can map the zero atom to
            # a nonzero boundary value. Avoid the legacy isclose tolerance,
            # which can label distinct fine-precision outputs as zero.
            if self.output_bins is not None:
                is_zero = self.output_bins.contains_atom(target, zero_value)
            else:
                lower, upper = self.bin_edges(target)
                is_zero = (lower <= zero_value) & (
                    (zero_value < upper) | ((upper == 1) & (zero_value == 1))
                )
            zero_log_prob = torch.logaddexp(zero_log_prob, nonzero_log_prob)
        return -torch.where(is_zero, zero_log_prob, nonzero_log_prob)

    def sample(
        self,
        hidden: torch.Tensor,
        zero_value: float,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw from the mixture truncated to the encoded range ``[-1, 1]``.

        The quantile transform makes every numeric marginal uniform on ``[-1, 1]``,
        a hard-edged distribution a smooth logistic mixture can only approximate by
        spilling mass past both edges. Clamping that spill piled it onto the two
        boundary values, and the inverse quantile map turns a boundary spike into
        the column's most extreme observed value -- which for a heavy-tailed column
        wrecks the mean and variance. Sampling from the truncated distribution by
        drawing the uniform from ``[F(-1), F(1)]`` instead redistributes that mass
        across the interior, where it belongs.

        ``negative_log_likelihood`` uses the same component truncation mass.
        Exact agreement for rounded outputs additionally requires output-precision
        bins and, for zero-inflated heads, the mixture likelihood option.

        Under ``boundary="reflect"`` the draw is truncated to ``[-3, 3]`` instead and
        folded once at each edge, which is exactly the distribution the reflected
        likelihood scores (see ``__init__``). Truncation is what turned a shifted
        component into a pile at the edge; folding puts it back on the shoulder.
        """

        parameters = self.distribution_parameters(hidden)
        logits, means, log_scales = parameters[:3]
        components = random_categorical(torch.softmax(logits, dim=-1), generator)
        selected_means = means.gather(-1, components.unsqueeze(-1)).squeeze(-1)
        selected_log_scales = log_scales.gather(-1, components.unsqueeze(-1)).squeeze(-1)
        scale = selected_log_scales.exp()
        span = self.REFLECTION_RANGE if self.boundary == "reflect" else 1.0
        lower = (-span - selected_means) / scale
        upper = (span - selected_means) / scale
        noise = random_uniform(
            tuple(selected_means.shape), selected_means.device, generator, selected_means.dtype
        )
        # q = (1-u) F(lower) + u F(upper). Compute BOTH q and 1-q
        # in log space: ordinary CDF subtraction loses the entire interval in
        # saturated tails. The survival mixture avoids rounding q up to one.
        noise = noise.clamp(torch.finfo(noise.dtype).eps, 1 - torch.finfo(noise.dtype).eps)
        log_u, log_one_minus_u = noise.log(), torch.log1p(-noise)
        log_cdf = torch.logaddexp(
            log_one_minus_u + F.logsigmoid(lower), log_u + F.logsigmoid(upper)
        )
        log_survival = torch.logaddexp(
            log_one_minus_u + F.logsigmoid(-lower), log_u + F.logsigmoid(-upper)
        )
        result = selected_means + scale * (log_cdf - log_survival)
        if self.boundary == "reflect":
            # One fold through each edge; a draw on [-3, 3] never needs more.
            result = torch.where(result > 1.0, 2.0 - result, result)
            result = torch.where(result < -1.0, -2.0 - result, result)
        if self.zero_inflated:
            zero_noise = random_uniform(
                tuple(result.shape), result.device, generator, result.dtype
            )
            choose_zero = zero_noise < torch.sigmoid(parameters[3])
            result = torch.where(
                choose_zero,
                torch.as_tensor(zero_value, device=result.device, dtype=result.dtype),
                result,
            )
        return self.canonical(result.clamp(-1.0, 1.0))

    def canonical(self, encoded: torch.Tensor) -> torch.Tensor:
        """Move a draw that fell inside an atom run to the run's centre.

        Every point of a run decodes to the same tied value, so this changes no
        output. What it changes is the *encoded* value, which is not only an
        intermediate: refinement passes, conditional generation and imputation feed
        sampled cells back to the tokenizer as context. Training only ever shows the
        tokenizer a tied value at the centre of its run (``TabularPreprocessor.
        _encode_base``), while a logistic draw lands anywhere in it -- and a run is as
        wide as the tie is heavy. On Online Shoppers ``Informational`` is 79% zeros, so
        its zero run spans ``[-1, 0.57]`` with centre ``-0.21``; under
        ``zero_inflated_likelihood: output_mixture`` the logistic branch explains
        almost all of those zeros and drew them at a mean of ``+0.16``, a position the
        tokenizer has never seen for that column and that sits closer to the encoding
        of ``1`` than to that of ``0``. Run 20261210-135219, sampled that way with two
        refinement rounds, came out 10-20 points short of the real zero rate on the
        coupled count/duration columns; a small-model replay shows the same direction
        (RUN_REVIEW_20261210.md), the full-size attribution was not yet confirmed when
        this was written.

        Snapping is ``encode(decode(x))`` restricted to tied values: the canonical
        representative the training data uses. It also restores the meaning of the
        encoded-axis diagnostics (``sample_std_ratio``, ``oracle_std_ratio``), which
        compare draws against real values that sit at run centres.
        """

        lower, upper = self.atom_run_lower, self.atom_run_upper
        if not lower.numel():
            return encoded
        run = (
            torch.searchsorted(lower, encoded.detach().contiguous(), right=True) - 1
        ).clamp_min(0)
        # Closed interval: a run's own edges are knots that decode to the tie as well.
        inside = (encoded >= lower[run]) & (encoded <= upper[run])
        centre = 0.5 * (lower[run] + upper[run])
        return torch.where(inside, centre.to(encoded.dtype), encoded)


@dataclass
class DecoderLoss:
    """Reconstruction losses, kept separate by likelihood family.

    Numeric and categorical terms used to be averaged together into one number.
    That hid the pathology described on :class:`MixtureLogisticHead` and made the
    two families share a single weight even though they were not on a common
    scale. They are comparable in nats now, but reporting them apart is what makes
    a future divergence visible.
    """

    numeric: torch.Tensor
    categorical: torch.Tensor
    missing: torch.Tensor


class HeterogeneousDecoder(nn.Module):
    def __init__(
        self,
        schema: DatasetSchema,
        preprocessor: TabularPreprocessor,
        model_config: dict,
    ):
        super().__init__()
        self.schema = schema
        self.preprocessor = preprocessor
        embedding_dim = int(model_config["embedding_dim"])
        components = int(model_config["continuous_mixture_components"])
        numeric_bins = str(model_config.get("numeric_likelihood_bins", "quantile"))
        if numeric_bins not in {"quantile", "output_precision"}:
            raise ValueError("numeric_likelihood_bins must be 'quantile' or 'output_precision'")
        zero_likelihood = str(model_config.get("zero_inflated_likelihood", "legacy"))
        if zero_likelihood not in {"legacy", "mixture", "output_mixture"}:
            raise ValueError("zero_inflated_likelihood must be 'legacy', 'mixture' or 'output_mixture'")
        # ``truncate`` is the historical behaviour, so a checkpoint whose saved config
        # predates the option decodes exactly as it was trained to.
        boundary = str(model_config.get("numeric_boundary", "truncate"))
        if boundary not in {"truncate", "reflect"}:
            raise ValueError("numeric_boundary must be 'truncate' or 'reflect'")
        value_heads: list[nn.Module] = []
        zero_values: list[float] = []
        for feature in schema.features:
            if feature.is_numeric:
                zero_inflated = bool(
                    feature.decoder and feature.decoder.startswith("zero_inflated")
                )
                value_heads.append(
                    MixtureLogisticHead(
                        embedding_dim,
                        components,
                        zero_inflated,
                        torch.from_numpy(preprocessor.encoded_quantile_knots(feature.name)),
                        zero_inflated_likelihood=zero_likelihood,
                        boundary=boundary,
                        atom_runs=tuple(
                            torch.from_numpy(edges)
                            for edges in preprocessor.encoded_atom_runs(feature.name)
                        ),
                        atom_interval=(
                            preprocessor.numeric_atom_interval(feature.name)
                            if zero_inflated and zero_likelihood == "output_mixture" else None
                        ),
                        output_bins=(
                            NumericOutputBins(preprocessor, feature)
                            if numeric_bins == "output_precision"
                            and feature.effective_decimal_places is not None else None
                        ),
                    )
                )
                zero_values.append(preprocessor.encoded_numeric_value(feature.name, 0.0))
            elif feature.is_discrete:
                value_heads.append(nn.Linear(embedding_dim, preprocessor.cardinality(feature.name)))
                zero_values.append(0.0)
            else:
                raise NotImplementedError(feature.kind.value)
        self.value_heads = nn.ModuleList(value_heads)
        self.missing_heads = nn.ModuleList([nn.Linear(embedding_dim, 1) for _ in schema.features])
        self.zero_values = tuple(zero_values)
        self.reconstructed = self._reconstructed_columns(schema, preprocessor)

    @staticmethod
    def _reconstructed_columns(
        schema: DatasetSchema,
        preprocessor: TabularPreprocessor,
    ) -> frozenset[int]:
        """Columns rebuilt from another column after sampling, so never worth decoding.

        A ``role: derived`` column with a fitted mapping is a deterministic function of
        its source, and ``TabularPreprocessor.reconstruct_derived`` already overwrites
        whatever the decoder produced. Training a head for it spends capacity learning a
        lookup and then throws the answer away -- on Adult the model disagreed with the
        mapping on 45% of sampled rows while the output was consistent regardless.

        The exemption requires a **non-nullable source**. If the source can be missing
        then reconstruction cannot cover every row, and the head has to stay trained to
        serve the rows it cannot reach.
        """

        exempt: set[int] = set()
        for target, source in preprocessor.derived_columns().items():
            if target not in schema.column_names or source not in schema.column_names:
                continue
            if schema.feature(source).nullable:
                continue
            exempt.add(schema.column_names.index(target))
        return frozenset(exempt)

    def loss(
        self,
        hidden: torch.Tensor,
        target_values: torch.Tensor,
        target_states: torch.Tensor,
        selection: torch.Tensor | None = None,
    ) -> DecoderLoss:
        observed = target_states == int(ValueState.OBSERVED)
        if selection is None:
            selection = torch.ones_like(observed)
        numeric_losses: list[torch.Tensor] = []
        categorical_losses: list[torch.Tensor] = []
        missing_losses: list[torch.Tensor] = []
        for index, feature in enumerate(self.schema.features):
            if index in self.reconstructed:
                continue
            selected = selection[:, index]
            # The missingness head is only meaningful for a nullable column. For the
            # rest the BCE target is all zeros, so the loss is trivially minimized and
            # then averaged in alongside the columns that matter -- on Adult that
            # diluted the signal by a factor of five (3 nullable columns of 15).
            if feature.nullable and bool(selected.any()):
                natural_missing = (
                    target_states[:, index] == int(ValueState.NATURAL_MISSING)
                ).float()
                missing_loss = F.binary_cross_entropy_with_logits(
                    self.missing_heads[index](hidden[:, index]).squeeze(-1)[selected],
                    natural_missing[selected],
                )
                missing_losses.append(missing_loss)
            value_selected = selected & observed[:, index]
            if not bool(value_selected.any()):
                continue
            head = self.value_heads[index]
            if feature.is_numeric:
                per_row = head.negative_log_likelihood(
                    hidden[:, index],
                    target_values[:, index],
                    self.zero_values[index],
                )
                numeric_losses.append(per_row[value_selected].mean())
            else:
                logits = head(hidden[:, index])
                categorical_losses.append(
                    F.cross_entropy(
                        logits[value_selected], target_values[value_selected, index].long()
                    )
                )
        zero = hidden.sum() * 0.0

        def mean(losses: list[torch.Tensor]) -> torch.Tensor:
            return torch.stack(losses).mean() if losses else zero

        return DecoderLoss(
            numeric=mean(numeric_losses),
            categorical=mean(categorical_losses),
            missing=mean(missing_losses),
        )

    def constraint_penalty(self, hidden: torch.Tensor) -> torch.Tensor:
        """Differentiable probability mass assigned to declared invalid combinations."""

        penalties: list[torch.Tensor] = []
        for constraint in self.schema.constraints:
            weight = float(constraint.parameters.get("weight", 1.0))
            if constraint.kind == "conditional_missing":
                condition = constraint.parameters["if"]
                source_name = str(condition["column"])
                target_name = str(constraint.parameters["target"])
                source_index = self.schema.column_names.index(source_name)
                target_index = self.schema.column_names.index(target_name)
                if not self.schema.features[source_index].is_discrete:
                    continue
                categories = self.preprocessor.categories(source_name)
                trigger = str(condition["equals"])
                if trigger not in categories:
                    continue
                source_logits = self.value_heads[source_index](hidden[:, source_index]).clone()
                source_logits[:, : TabularPreprocessor.CATEGORY_OFFSET] = _forbidden_logit(
                    source_logits
                )
                source_probability = torch.softmax(source_logits, dim=-1)[
                    :, categories.index(trigger) + TabularPreprocessor.CATEGORY_OFFSET
                ]
                target_missing_probability = torch.sigmoid(
                    self.missing_heads[target_index](hidden[:, target_index]).squeeze(-1)
                )
                penalties.append(
                    weight * (source_probability * (1.0 - target_missing_probability)).mean()
                )
            elif constraint.kind == "derived_mapping":
                source_name = str(constraint.parameters["source"])
                target_name = str(constraint.parameters["target"])
                source_index = self.schema.column_names.index(source_name)
                target_index = self.schema.column_names.index(target_name)
                if not (
                    self.schema.features[source_index].is_discrete
                    and self.schema.features[target_index].is_discrete
                ):
                    continue
                if target_index in self.reconstructed:
                    # The target is rebuilt from this exact mapping after sampling, so
                    # there is nothing left to penalize -- and its head is untrained,
                    # which would make the penalty noise rather than a signal.
                    continue
                source_logits = self.value_heads[source_index](hidden[:, source_index]).clone()
                target_logits = self.value_heads[target_index](hidden[:, target_index]).clone()
                source_logits[:, : TabularPreprocessor.CATEGORY_OFFSET] = _forbidden_logit(
                    source_logits
                )
                target_logits[:, : TabularPreprocessor.CATEGORY_OFFSET] = _forbidden_logit(
                    target_logits
                )
                source_probability = torch.softmax(source_logits, dim=-1)
                target_probability = torch.softmax(target_logits, dim=-1)
                valid_probability = hidden.new_zeros(hidden.shape[0])
                source_categories = self.preprocessor.categories(source_name)
                target_categories = self.preprocessor.categories(target_name)
                mapping = constraint.parameters["mapping"]
                for source_offset, source_value in enumerate(source_categories):
                    mapped = mapping.get(source_value, mapping.get(str(source_value)))
                    if mapped is None or str(mapped) not in target_categories:
                        continue
                    source_id = source_offset + TabularPreprocessor.CATEGORY_OFFSET
                    target_id = (
                        target_categories.index(str(mapped))
                        + TabularPreprocessor.CATEGORY_OFFSET
                    )
                    valid_probability = valid_probability + (
                        source_probability[:, source_id] * target_probability[:, target_id]
                    )
                penalties.append(weight * (1.0 - valid_probability).mean())
        return torch.stack(penalties).mean() if penalties else hidden.sum() * 0.0

    @torch.no_grad()
    def sample(
        self,
        hidden: torch.Tensor,
        categorical_allowed: dict[int, torch.Tensor] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, column_count, _ = hidden.shape
        values = torch.zeros((batch_size, column_count), device=hidden.device)
        states = torch.full(
            (batch_size, column_count),
            int(ValueState.OBSERVED),
            dtype=torch.long,
            device=hidden.device,
        )
        for index, feature in enumerate(self.schema.features):
            if index in self.reconstructed:
                # Rebuilt from its source immediately after decoding, and its head is
                # untrained, so drawing here would be noise the caller discards. The
                # placeholder is a valid encoded value: reconstruction overwrites every
                # row, because the exemption is only granted for a non-nullable source.
                continue
            if feature.nullable:
                missing_probability = torch.sigmoid(
                    self.missing_heads[index](hidden[:, index]).squeeze(-1)
                )
                noise = random_uniform(
                    tuple(missing_probability.shape),
                    missing_probability.device,
                    generator,
                    missing_probability.dtype,
                )
                missing = noise < missing_probability
                states[missing, index] = int(ValueState.NATURAL_MISSING)
            head = self.value_heads[index]
            if feature.is_numeric:
                values[:, index] = head.sample(
                    hidden[:, index], self.zero_values[index], generator=generator
                )
            else:
                logits = head(hidden[:, index]).clone()
                forbidden = _forbidden_logit(logits)
                logits[:, : TabularPreprocessor.CATEGORY_OFFSET] = forbidden
                if categorical_allowed is not None and index in categorical_allowed:
                    allowed = categorical_allowed[index]
                    if allowed.shape != logits.shape or allowed.dtype is not torch.bool:
                        raise ValueError(
                            f"categorical support for {feature.name!r} must be a boolean "
                            f"tensor with shape {tuple(logits.shape)}"
                        )
                    if allowed.device != logits.device:
                        raise ValueError(
                            f"categorical support for {feature.name!r} must be on "
                            f"device {logits.device}"
                        )
                    # Checked on the mask, not on the logits: with a finite fill value
                    # an empty support is no longer detectable after masking.
                    permitted = allowed.clone()
                    permitted[:, : TabularPreprocessor.CATEGORY_OFFSET] = False
                    if not bool(permitted.any(dim=1).all()):
                        raise ValueError(
                            f"categorical support for {feature.name!r} is empty for some rows"
                        )
                    logits.masked_fill_(~allowed, forbidden)
                values[:, index] = random_categorical(
                    torch.softmax(logits, dim=-1), generator
                ).float()
        return values, states
