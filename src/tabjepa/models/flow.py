"""Conditional joint rectified flow over JEPA target residuals."""

from __future__ import annotations

import math

import torch
from torch import nn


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
        self.input_projection = nn.Linear(embedding_dim * 3, embedding_dim)
        self.time_embedding = TimeEmbedding(embedding_dim)
        layer = nn.TransformerDecoderLayer(
            d_model=embedding_dim,
            nhead=int(model_config["attention_heads"]),
            dim_feedforward=embedding_dim * int(model_config["feedforward_multiplier"]),
            dropout=float(model_config["dropout"]),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerDecoder(layer, num_layers=int(model_config["flow_layers"]))
        self.output = nn.Sequential(
            nn.LayerNorm(embedding_dim), nn.Linear(embedding_dim, embedding_dim)
        )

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
        """Draw the flow's noise and time, optionally from a fixed generator.

        Without a generator the loss is stochastic, which is correct for training
        but makes a validation number that cannot be compared between epochs.
        Generators are drawn on their own device (CPU during validation, so the
        behaviour is identical on every backend) and then moved.
        """

        if generator is None:
            return (
                torch.randn_like(residual_1),
                torch.rand(residual_1.shape[0], device=residual_1.device),
            )
        residual_0 = torch.randn(
            residual_1.shape, generator=generator, dtype=residual_1.dtype
        )
        time = torch.rand(residual_1.shape[0], generator=generator, dtype=residual_1.dtype)
        return residual_0.to(residual_1.device), time.to(residual_1.device)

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
        residual_1 = target_embeddings.detach() - predicted
        residual_0, time = self._draw(residual_1, generator)
        residual_t = (1.0 - time[:, None, None]) * residual_0 + time[:, None, None] * residual_1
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
    ) -> torch.Tensor:
        residual = torch.randn_like(predicted)
        step_size = 1.0 / steps
        for step in range(steps):
            time = torch.full(
                (predicted.shape[0],),
                (step + 0.5) / steps,
                device=predicted.device,
            )
            residual = residual + step_size * self.velocity(
                residual,
                time,
                predicted,
                queries,
                memory,
                memory_padding,
            )
        return predicted + residual
