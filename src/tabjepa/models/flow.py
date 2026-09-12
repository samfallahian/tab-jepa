"""Conditional joint rectified flow over JEPA target residuals."""

from __future__ import annotations

import math

import torch
from torch import nn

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
        # Scalar defaults broadcast until training calibrates per-column/dimension
        # statistics. Legacy configs have no extra state-dict keys.
        self.register_buffer(
            "residual_location", torch.tensor(0.0), persistent=self.normalize_residuals
        )
        self.register_buffer(
            "residual_scale", torch.tensor(1.0), persistent=self.normalize_residuals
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

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Calibration expands scalar defaults to (columns, embedding_dim).
        for name in ("residual_location", "residual_scale"):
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
        residual_1 = (
            target_embeddings.detach() - predicted.detach() - self.residual_location
        ) / self.residual_scale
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
        if steps <= 0:
            raise ValueError("steps must be positive")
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
            velocity = self.velocity(
                residual,
                time,
                predicted,
                queries,
                memory,
                memory_padding,
            ).masked_fill(~active, 0.0)
            proposal = residual + step_size * velocity
            if self.solver == "heun":
                next_velocity = self.velocity(
                    proposal, time + step_size, predicted, queries, memory, memory_padding
                ).masked_fill(~active, 0.0)
                residual = residual + 0.5 * step_size * (velocity + next_velocity)
            else:
                residual = proposal
        generated = predicted + self.residual_location + self.residual_scale * residual
        return torch.where(active, generated, predicted)
