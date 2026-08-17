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

    def _encode(
        self,
        values: torch.Tensor,
        states: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The forward half every loss shares: one online pass and one EMA pass.

        Factored out so the joint stage can compute it once instead of once per loss
        family. Beyond the wasted compute, running it twice while dropout is active
        produced two *different* memories, so the flow was conditioned on a memory
        the JEPA loss had never seen.
        """

        corrupted_values, corrupted_states = corrupt_for_context(values, states, target_mask)
        memory, memory_padding = self.jepa.encode_online(
            corrupted_values, corrupted_states, hidden_features=target_mask
        )
        predicted, queries = self.jepa.predict_targets(memory, memory_padding)
        target = self.jepa.encode_target(values, states)
        return memory, memory_padding, predicted, queries, target

    def _representation_terms(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        values: torch.Tensor,
        states: torch.Tensor,
        target_mask: torch.Tensor,
        diagnostics: bool,
    ) -> dict[str, torch.Tensor]:
        # ``target`` is produced under ``no_grad``; this trains the decoder heads
        # to read the target-encoder space without touching the EMA branch.
        predicted_loss = self.decoder.loss(predicted, values, states, selection=target_mask)
        target_loss = self.decoder.loss(target, values, states, selection=target_mask)
        losses = {
            "jepa": self.jepa.jepa_loss(predicted, target, target_mask),
            "decode_numeric": predicted_loss.numeric + target_loss.numeric,
            "decode_categorical": predicted_loss.categorical + target_loss.categorical,
            "missing": predicted_loss.missing + target_loss.missing,
            "constraint": self.decoder.constraint_penalty(predicted),
        }
        if diagnostics:
            losses.update(self.jepa.collapse_diagnostics(target, target_mask))
        return losses

    def representation_losses(
        self,
        values: torch.Tensor,
        states: torch.Tensor,
        target_mask: torch.Tensor,
        diagnostics: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Losses for the representation stage.

        The decoder is supervised on exactly the embeddings it consumes at
        sampling time. Decoding a clean full-visibility pass instead would be a
        near-identity task -- each column token carries its own value embedding
        straight through the pre-LN residual stream -- and would leave the
        decoder untrained on the predictor/target space the flow generates into.
        Both decode terms are therefore restricted to masked positions.

        ``decode_numeric`` and ``decode_categorical`` are reported apart because
        they are separate likelihood families with separate failure modes; see
        :class:`~tabjepa.models.decoders.DecoderLoss`. With ``diagnostics``, the
        collapse instrumentation for the EMA target branch is included as well --
        it involves an eigendecomposition, so it is off on the training path and
        on for validation, which is the per-epoch curve worth watching.
        """

        _, _, predicted, _, target = self._encode(values, states, target_mask)
        return self._representation_terms(
            predicted, target, values, states, target_mask, diagnostics
        )

    def flow_loss(
        self,
        values: torch.Tensor,
        states: torch.Tensor,
        target_mask: torch.Tensor,
        backbone_grad: bool,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        context = torch.enable_grad() if backbone_grad else torch.no_grad()
        with context:
            memory, memory_padding, predicted, queries, target = self._encode(
                values, states, target_mask
            )
        return self.flow.loss(
            target,
            predicted,
            queries,
            memory,
            memory_padding,
            target_mask,
            generator=generator,
        )

    def joint_losses(
        self,
        values: torch.Tensor,
        states: torch.Tensor,
        target_mask: torch.Tensor,
        generator: torch.Generator | None = None,
        diagnostics: bool = False,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Both loss families from a single shared forward pass.

        ``representation_losses`` followed by ``flow_loss`` runs the online encoder,
        the predictor and the EMA encoder twice for quantities that are identical by
        construction -- four encoder passes where two suffice. This computes them
        once. Gradient scope follows the caller: the joint stage runs it under grad,
        validation under ``no_grad``.
        """

        memory, memory_padding, predicted, queries, target = self._encode(
            values, states, target_mask
        )
        representation = self._representation_terms(
            predicted, target, values, states, target_mask, diagnostics
        )
        flow = self.flow.loss(
            target,
            predicted,
            queries,
            memory,
            memory_padding,
            target_mask,
            generator=generator,
        )
        return representation, flow

    @torch.no_grad()
    def sample_unconditional(
        self,
        rows: int,
        device: torch.device,
        flow_steps: int,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample complete rows without any observed context."""

        if rows <= 0:
            raise ValueError("rows must be positive")
        column_count = len(self.schema.features)
        values = torch.zeros((rows, column_count), device=device)
        states = torch.full(
            (rows, column_count),
            int(ValueState.ARTIFICIAL_MASK),
            dtype=torch.long,
            device=device,
        )
        condition_mask = torch.zeros((rows, column_count), dtype=torch.bool, device=device)
        return self.sample_conditional(
            values, states, condition_mask, flow_steps, generator=generator
        )

    @torch.no_grad()
    def sample_conditional(
        self,
        values: torch.Tensor,
        states: torch.Tensor,
        condition_mask: torch.Tensor,
        flow_steps: int,
        support_values: torch.Tensor | None = None,
        support_states: torch.Tensor | None = None,
        support_mask: torch.Tensor | None = None,
        categorical_allowed: dict[int, torch.Tensor] | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Complete rows while preserving the cells selected by ``condition_mask``.

        ``values`` and ``states`` contain encoded condition values. Unselected cells
        may contain placeholders; they are hidden from the context encoder. The mask
        may differ by row, which also makes this the low-level imputation API.
        """

        column_count = len(self.schema.features)
        expected_shape = (values.shape[0], column_count) if values.ndim == 2 else None
        if expected_shape is None or values.shape != expected_shape:
            raise ValueError(
                f"values must have shape (rows, {column_count}); got {tuple(values.shape)}"
            )
        if states.shape != values.shape or condition_mask.shape != values.shape:
            raise ValueError("values, states, and condition_mask must have equal shapes")
        if values.shape[0] == 0:
            raise ValueError("at least one row is required")
        if states.device != values.device or condition_mask.device != values.device:
            raise ValueError("values, states, and condition_mask must be on the same device")
        if condition_mask.dtype is not torch.bool:
            raise TypeError("condition_mask must have boolean dtype")
        support_items = (support_values, support_states, support_mask)
        if any(item is not None for item in support_items):
            if not all(item is not None for item in support_items):
                raise ValueError("support_values, support_states, and support_mask are all required")
            assert support_values is not None
            assert support_states is not None
            assert support_mask is not None
            if (
                support_values.shape != values.shape
                or support_states.shape != values.shape
                or support_mask.shape != values.shape
            ):
                raise ValueError("constraint support tensors must match values shape")
            if support_mask.dtype is not torch.bool:
                raise TypeError("support_mask must have boolean dtype")
            if (
                support_values.device != values.device
                or support_states.device != values.device
                or support_mask.device != values.device
            ):
                raise ValueError("constraint support tensors must be on the values device")
            if bool((support_mask & condition_mask).any()):
                raise ValueError("constraint support cannot overwrite explicit conditions")
        if flow_steps <= 0:
            raise ValueError("flow_steps must be positive")

        target_mask = ~condition_mask
        if not bool(target_mask.any()):
            return values.clone(), states.clone()
        memory, memory_padding = self.jepa.encode_online(
            values, states, hidden_features=target_mask
        )
        predicted, queries = self.jepa.predict_targets(memory, memory_padding)
        sampled_embeddings = self.flow.sample(
            predicted,
            queries,
            memory,
            memory_padding,
            steps=flow_steps,
            generator=generator,
        )
        sampled_values, sampled_states = self.decoder.sample(
            sampled_embeddings,
            categorical_allowed=categorical_allowed,
            generator=generator,
        )
        if support_mask is not None:
            assert support_values is not None and support_states is not None
            sampled_values = torch.where(support_mask, support_values, sampled_values)
            sampled_states = torch.where(support_mask, support_states, sampled_states)
        sampled_values = torch.where(condition_mask, values, sampled_values)
        sampled_states = torch.where(condition_mask, states, sampled_states)
        return sampled_values, sampled_states
