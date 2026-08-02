"""End-to-end TabJEPA plus residual-flow model."""

from __future__ import annotations

import torch
from torch import nn

from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.masking import corrupt_for_context
from tabjepa.models.decoders import HeterogeneousDecoder
from tabjepa.models.flow import ResidualFlow
from tabjepa.models.jepa import TabJEPA
from tabjepa.schema import DatasetSchema, ValueState


class TabJEPAFlowModel(nn.Module):
    def __init__(
        self,
        schema: DatasetSchema,
        preprocessor: TabularPreprocessor,
        relationship_matrix: torch.Tensor,
        model_config: dict,
    ):
        super().__init__()
        self.schema = schema
        self.jepa = TabJEPA(schema, preprocessor, relationship_matrix, model_config)
        self.flow = ResidualFlow(model_config)
        self.decoder = HeterogeneousDecoder(schema, preprocessor, model_config)

    def representation_losses(
        self,
        values: torch.Tensor,
        states: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        corrupted_values, corrupted_states = corrupt_for_context(values, states, target_mask)
        memory, memory_padding = self.jepa.encode_online(
            corrupted_values, corrupted_states, hidden_features=target_mask
        )
        predicted, _ = self.jepa.predict_targets(memory, memory_padding)
        target = self.jepa.encode_target(values, states)
        clean_online, _ = self.jepa.encode_online(values, states, hidden_features=None)
        decoder_loss = self.decoder.loss(clean_online[:, 1:], values, states)
        return {
            "jepa": self.jepa.jepa_loss(predicted, target, target_mask),
            "decode": decoder_loss.value,
            "missing": decoder_loss.missing,
        }

    def flow_loss(
        self,
        values: torch.Tensor,
        states: torch.Tensor,
        target_mask: torch.Tensor,
        backbone_grad: bool,
    ) -> torch.Tensor:
        context = torch.enable_grad() if backbone_grad else torch.no_grad()
        with context:
            corrupted_values, corrupted_states = corrupt_for_context(values, states, target_mask)
            memory, memory_padding = self.jepa.encode_online(
                corrupted_values, corrupted_states, hidden_features=target_mask
            )
            predicted, queries = self.jepa.predict_targets(memory, memory_padding)
            target = self.jepa.encode_target(values, states)
        return self.flow.loss(
            target,
            predicted,
            queries,
            memory,
            memory_padding,
            target_mask,
        )

    @torch.no_grad()
    def sample_unconditional(
        self,
        rows: int,
        device: torch.device,
        flow_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        column_count = len(self.schema.features)
        values = torch.zeros((rows, column_count), device=device)
        states = torch.full(
            (rows, column_count),
            int(ValueState.ARTIFICIAL_MASK),
            dtype=torch.long,
            device=device,
        )
        target_mask = torch.ones((rows, column_count), dtype=torch.bool, device=device)
        memory, memory_padding = self.jepa.encode_online(
            values, states, hidden_features=target_mask
        )
        predicted, queries = self.jepa.predict_targets(memory, memory_padding)
        sampled_embeddings = self.flow.sample(
            predicted, queries, memory, memory_padding, steps=flow_steps
        )
        return self.decoder.sample(sampled_embeddings)
