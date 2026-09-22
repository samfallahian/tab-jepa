"""Conditional joint rectified flow over JEPA target residuals."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from tabjepa.device import random_normal
from tabjepa.models.initialization import initialize_transformer_layers


class TimeEmbedding(nn.Module):
    """Sinusoidal features for the flow time variable.

    ``time`` lives in ``[0, 1]`` while the frequency band spans ``[1e-4, 1]``, so
    without rescaling no angle ever exceeds one radian: every sinusoid stays on
    its near-linear segment and the embedding is close to constant across the
    whole interval (measured ``cos(emb(0), emb(1)) = 0.972``). That leaves the
    velocity network with an effectively time-independent conditioning signal.
    ``TIME_SCALE`` maps the unit interval across the band the way DDPM-style
    embeddings do, restoring temporal resolution near ``t -> 1`` where sample
    fidelity is decided.
    """

    TIME_SCALE = 1000.0

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 2),
            nn.SiLU(),
            nn.Linear(embedding_dim * 2, embedding_dim),
        )

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        half = self.embedding_dim // 2
        frequencies = torch.exp(torch.linspace(0, -math.log(10_000), half, device=time.device))
        angles = (time * self.TIME_SCALE).unsqueeze(-1) * frequencies.unsqueeze(0)
        embedding = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        if embedding.shape[-1] < self.embedding_dim:
            embedding = torch.nn.functional.pad(embedding, (0, 1))
        return self.projection(embedding)


class ResidualFlow(nn.Module):
    def __init__(self, model_config: dict):
        super().__init__()
        embedding_dim = int(model_config["embedding_dim"])
        self.normalize_residuals = bool(model_config.get("flow_normalize_residuals", False))
        self.scale_floor = float(model_config.get("flow_residual_scale_floor", 0.05))
        if not math.isfinite(self.scale_floor) or self.scale_floor <= 0:
            raise ValueError("flow_residual_scale_floor must be finite and positive")
        # Whitening rotates each column's residual into its principal basis before
        # scaling, instead of scaling per dimension.
        #
        # **This made things much worse and is off by default. Read before enabling.**
        # The motivation was real -- per-dimension scaling matches D marginal variances,
        # which is not the covariance -- but the premise was wrong. It rested on the
        # target embeddings having effective rank ~40-75 of 192; that figure comes from
        # ``collapse_diagnostics``, which measures *L2-normalized* embeddings *pooled
        # across columns*. The quantity that actually matters here, the per-column
        # residual covariance, has effective rank **2.5-3.3** on every benchmark
        # dataset: a column's target embedding is dominated by that column's own value,
        # so it lies near a one-dimensional curve in 192 dimensions.
        #
        # Whitening such a covariance produces ~3 unit-variance axes and ~189 axes
        # pinned at ``flow_residual_scale_floor``. The flow transports isotropic noise
        # in all 192 dimensions, so its MSE objective becomes dominated by collapsing
        # 189 null directions while the axes carrying the data -- and all cross-column
        # structure -- receive a ~3/192 share of the gradient. Run 20260919-203732
        # measured the result: association retention 90.8 -> 26.5, 82.0 -> 28.2,
        # 57.0 -> 15.9, 53.4 -> 25.7, with the flow's best epoch at 20-70 of 200-250
        # rather than 360-460, while ``oracle_assoc_retention`` (0.91-0.98) and
        # ``oracle_std_ratio`` (~1.00) confirmed the representation and decoder were
        # untouched. Per-dimension scaling preserves rank and correlated directions;
        # it does not make a low-rank residual full-rank or guarantee conditioning.
        # Its better benchmark results are empirical, not evidence of full rank.
        #
        # ``set_residual_covariance`` now refuses a spectrum this degenerate. A
        # defensible version of this idea would have to model the low-rank structure
        # rather than whiten it -- it is not a scaling change.
        self.whiten_residuals = bool(model_config.get("flow_residual_whitening", False))
        if self.whiten_residuals and not self.normalize_residuals:
            raise ValueError("flow_residual_whitening requires flow_normalize_residuals")
        # Scalar defaults broadcast until training calibrates per-column/dimension
        # statistics. Legacy configs have no extra state-dict keys.
        self.register_buffer(
            "residual_location", torch.tensor(0.0), persistent=self.normalize_residuals
        )
        self.register_buffer(
            "residual_scale", torch.tensor(1.0), persistent=self.normalize_residuals
        )
        # (columns, dim, dim): ``z = (r - location) @ whiten`` and ``r = z @ unwhiten +
        # location``. Identity-like scalars until calibrated.
        self.register_buffer(
            "residual_whiten", torch.tensor(1.0), persistent=self.whiten_residuals
        )
        self.register_buffer(
            "residual_unwhiten", torch.tensor(1.0), persistent=self.whiten_residuals
        )
        self.solver = str(model_config.get("flow_solver", "euler"))
        if self.solver not in {"euler", "heun"}:
            raise ValueError("flow_solver must be 'euler' or 'heun'")
        self.input_projection = nn.Linear(embedding_dim * 3, embedding_dim)
        self.time_embedding = TimeEmbedding(embedding_dim)
        layer = nn.TransformerDecoderLayer(
            d_model=embedding_dim,
            nhead=int(model_config["attention_heads"]),
            dim_feedforward=embedding_dim * int(model_config["feedforward_multiplier"]),
            dropout=float(model_config.get("flow_dropout", model_config["dropout"])),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerDecoder(layer, num_layers=int(model_config["flow_layers"]))
        if bool(model_config.get("independent_transformer_init", False)):
            initialize_transformer_layers(self.transformer.layers)
        self.output = nn.Sequential(
            nn.LayerNorm(embedding_dim), nn.Linear(embedding_dim, embedding_dim)
        )
        # Diagnostic only, never serialized: per unconditional ``sample`` call, the mean
        # over (column, dimension) of the sampled *normalized* residual's standard
        # deviation over rows. Calibration makes the real residual unit-variance per
        # dimension, so this reads 1.0 for a flow that reproduces the marginal spread
        # of its own target and below 1.0 for one that contracts -- which separates
        # "the flow under-disperses in embedding space" from "the decoder shrinks
        # what it is given". Run 20260918-195538's decoded values sat at 0.93-0.95 of
        # the real encoded spread for 200 epochs; this says whether the flow did it.
        self.sample_dispersion_log: list[float] = []

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Calibration expands scalar defaults to (columns, embedding_dim) or, for the
        # whitening matrices, (columns, embedding_dim, embedding_dim).
        for name in ("residual_location", "residual_scale", "residual_whiten", "residual_unwhiten"):
            key = prefix + name
            if key in state_dict:
                setattr(
                    self, name,
                    torch.empty_like(state_dict[key], device=self.output[0].weight.device),
                )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @torch.no_grad()
    def set_residual_statistics(self, location: torch.Tensor, scale: torch.Tensor) -> None:
        if location.shape != scale.shape or location.ndim != 2:
            raise ValueError("residual statistics must have equal (columns, dimensions) shapes")
        if not bool(torch.isfinite(location).all() & torch.isfinite(scale).all()):
            raise ValueError("residual statistics must be finite")
        self.residual_location = location.to(self.residual_location).detach().clone()
        self.residual_scale = scale.to(self.residual_scale).clamp_min(self.scale_floor).detach().clone()

    @torch.no_grad()
    def set_residual_covariance(self, location: torch.Tensor, covariance: torch.Tensor) -> None:
        """Calibrate whitening from per-column residual covariances ``(C, D, D)``.

        Eigen-decomposes each covariance; the per-axis standard deviation is floored
        at ``scale_floor`` exactly as the per-dimension scale is, so a near-null
        principal direction is neither inflated to unit variance nor divided by zero.
        ``residual_scale`` is set to the floored eigen-standard-deviations so the
        calibration log and diagnostics keep their meaning.
        """

        if not self.whiten_residuals:
            raise RuntimeError("set_residual_covariance requires flow_residual_whitening")
        if location.ndim != 2 or covariance.shape != (*location.shape, location.shape[1]):
            raise ValueError("covariance must have shape (columns, dimensions, dimensions)")
        if not bool(torch.isfinite(location).all() & torch.isfinite(covariance).all()):
            raise ValueError("residual statistics must be finite")
        symmetric = 0.5 * (covariance + covariance.transpose(-1, -2)).double()
        eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
        raw_scale = eigenvalues.clamp_min(0.0).sqrt()
        scale = raw_scale.clamp_min(self.scale_floor)
        # A floored axis is one the whitened flow must drive to zero from unit-variance
        # noise, contributing loss but no information. When most axes are floored, the
        # objective is dominated by that collapse and cross-column structure is lost --
        # measured, not hypothetical: see the class comment and run 20260919-203732.
        floored = float((raw_scale <= self.scale_floor).double().mean())
        if floored > 0.5:
            share = scale.square() / scale.square().sum(dim=-1, keepdim=True)
            rank = float(
                torch.exp(-(share * share.clamp_min(1e-12).log()).sum(dim=-1)).median()
            )
            raise ValueError(
                f"flow_residual_whitening: {floored:.0%} of principal axes are at the "
                f"scale floor {self.scale_floor} and the residual covariance's median "
                f"effective rank is {rank:.1f} of {scale.shape[-1]}. Whitening this "
                "spectrum leaves the flow transporting isotropic noise onto a "
                "near-degenerate target and destroys cross-column structure (run "
                "20260919-203732: association retention fell by 30-45 points). Use "
                "per-dimension scaling (flow_residual_whitening: false)."
            )
        whiten = eigenvectors / scale.unsqueeze(-2)             # V diag(1/s)
        unwhiten = eigenvectors.transpose(-1, -2) * scale.unsqueeze(-1)  # diag(s) V^T
        device = self.output[0].weight.device
        self.residual_location = location.to(device=device, dtype=torch.float32).detach().clone()
        self.residual_scale = scale.to(device=device, dtype=torch.float32).detach().clone()
        self.residual_whiten = whiten.to(device=device, dtype=torch.float32).detach().clone()
        self.residual_unwhiten = unwhiten.to(device=device, dtype=torch.float32).detach().clone()

    def normalize(self, residual: torch.Tensor) -> torch.Tensor:
        """Encoder-space residual ``(B, C, D)`` -> the flow's unit-scale coordinates."""

        centered = residual - self.residual_location
        if self.whiten_residuals and self.residual_whiten.ndim == 3:
            return torch.einsum("bcd,cde->bce", centered, self.residual_whiten)
        return centered / self.residual_scale

    def denormalize(self, normalized: torch.Tensor) -> torch.Tensor:
        """Inverse of :meth:`normalize`."""

        if self.whiten_residuals and self.residual_unwhiten.ndim == 3:
            return torch.einsum("bce,ced->bcd", normalized, self.residual_unwhiten) + self.residual_location
        return self.residual_location + self.residual_scale * normalized

    def velocity(
        self,
        residual_t: torch.Tensor,
        time: torch.Tensor,
        predicted: torch.Tensor,
        queries: torch.Tensor,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
    ) -> torch.Tensor:
        time_tokens = self.time_embedding(time).unsqueeze(1).expand_as(residual_t)
        target = self.input_projection(torch.cat((residual_t, predicted, queries), dim=-1))
        target = target + time_tokens
        hidden = self.transformer(
            target,
            memory,
            memory_key_padding_mask=memory_padding,
        )
        return self.output(hidden)

    @staticmethod
    def _draw(
        residual_1: torch.Tensor,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw the flow's noise and a stratified time, optionally from a generator.

        The loss is a Monte Carlo estimate of an integral over ``t in [0, 1]``, and
        drawing one independent uniform per row leaves that estimate noisier than it
        needs to be: with 256 rows, iid draws leave gaps and clusters across the
        interval every step. Times are instead drawn as a *low-discrepancy* set --
        one random offset shared by the batch, plus an even stride, randomly
        assigned to rows (Kingma et al.'s variance-reduction trick for diffusion
        training). Each batch then covers the interval evenly, the estimator stays
        unbiased, and it costs one extra random number.

        **Not per column, deliberately.** The obvious alternative is a separate time
        per row *and* column, which multiplies the number of distinct time points by
        ``C``. But ``sample`` integrates every column along one shared clock, so the
        equal-time diagonal is the only configuration the network is ever asked to
        evaluate -- and under independent per-column times that diagonal has
        probability zero. For 15 columns, the chance that all of them land within
        even a 0.05-wide window is 9e-18 (measured: zero occurrences in two million
        draws), so the sampler would be querying a region training never visits.
        Per-column time is the right move only
        alongside a sampler that staggers columns in time, which is a much larger
        change with no evidence behind it yet.

        Without a generator the draw is stochastic, which is correct for training
        but makes a validation number that cannot be compared between epochs.
        Generators are drawn on their own device (CPU during validation, so the
        behaviour is identical on every backend) and then moved.
        """

        rows = residual_1.shape[0]
        device = residual_1.device
        if generator is None:
            residual_0 = torch.randn_like(residual_1)
            offset = torch.rand(1, device=device, dtype=residual_1.dtype)
            order = torch.randperm(rows, device=device)
        else:
            residual_0 = torch.randn(
                residual_1.shape, generator=generator, dtype=residual_1.dtype
            ).to(device)
            offset = torch.rand(1, generator=generator, dtype=residual_1.dtype).to(device)
            order = torch.randperm(rows, generator=generator).to(device)
        stride = torch.arange(rows, device=device, dtype=residual_1.dtype) / rows
        time = torch.remainder(offset + stride, 1.0)[order]
        return residual_0, time

    def loss(
        self,
        target_embeddings: torch.Tensor,
        predicted: torch.Tensor,
        queries: torch.Tensor,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        target_mask: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        # ``predicted`` is detached *here*, where it defines the regression target,
        # and left attached below, where it conditions the velocity network. With it
        # attached in both places the flow loss rewarded the predictor for making the
        # residual easy to model -- shrinking it, or reducing its variance -- which is
        # a different objective from the JEPA cosine loss applied to the same tensor,
        # and at ``lambda_flow: 1.0`` it was not down-weighted. The backbone can still
        # adapt to the flow through the conditioning path, which is the deliberate
        # channel for it.
        residual_1 = self.normalize(target_embeddings.detach() - predicted.detach())
        residual_0, time = self._draw(residual_1, generator)
        residual_t = (1.0 - time[:, None, None]) * residual_0 + time[:, None, None] * residual_1
        # Observed columns are supplied through memory. Their clean target residuals
        # depend on the *entire* row and would leak hidden values through self-attention.
        # Clamp these tokens identically in training and integration.
        residual_t = residual_t.masked_fill(~target_mask.unsqueeze(-1), 0.0)
        target_velocity = residual_1 - residual_0
        predicted_velocity = self.velocity(
            residual_t,
            time,
            predicted,
            queries,
            memory,
            memory_padding,
        )
        squared = (predicted_velocity - target_velocity).pow(2).mean(dim=-1)
        return squared[target_mask].mean()

    @torch.no_grad()
    def sample(
        self,
        predicted: torch.Tensor,
        queries: torch.Tensor,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        steps: int,
        generator: torch.Generator | None = None,
        target_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.integrate(
            predicted, queries, memory, memory_padding, steps, generator, target_mask,
            record_dispersion=True,
        )

    def integrate(
        self,
        predicted: torch.Tensor,
        queries: torch.Tensor,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
        steps: int,
        generator: torch.Generator | None = None,
        target_mask: torch.Tensor | None = None,
        *,
        checkpoint_velocity: bool = False,
        record_dispersion: bool = False,
    ) -> torch.Tensor:
        """The sampling ODE, optionally differentiable for sample-level losses.

        Checkpoint velocity evaluations to avoid retaining every transformer's
        activations. Callers training through this path must use eval mode, just
        as inference does; eval mode does not disable parameter gradients.
        """
        if steps <= 0:
            raise ValueError("steps must be positive")

        def field(residual, time):
            args = (residual, time, predicted, queries, memory, memory_padding)
            if checkpoint_velocity and torch.is_grad_enabled():
                return checkpoint(self.velocity, *args, use_reentrant=False)
            return self.velocity(*args)

        active = (
            torch.ones_like(predicted[..., 0], dtype=torch.bool)
            if target_mask is None else target_mask
        ).unsqueeze(-1)
        residual = random_normal(
            tuple(predicted.shape), predicted.device, generator, predicted.dtype
        ).masked_fill(~active, 0.0)
        step_size = 1.0 / steps
        for step in range(steps):
            time = torch.full(
                (predicted.shape[0],),
                step / steps,
                device=predicted.device,
                dtype=predicted.dtype,
            )
            velocity = field(residual, time).masked_fill(~active, 0.0)
            proposal = residual + step_size * velocity
            if self.solver == "heun":
                next_velocity = field(proposal, time + step_size).masked_fill(~active, 0.0)
                residual = residual + 0.5 * step_size * (velocity + next_velocity)
            else:
                residual = proposal
        if record_dispersion and predicted.shape[0] > 1 and bool(active.all()):
            self.sample_dispersion_log.append(float(residual.float().std(dim=0).mean()))
        generated = predicted + self.denormalize(residual)
        return torch.where(active, generated, predicted)
