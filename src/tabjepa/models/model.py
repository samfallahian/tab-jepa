"""End-to-end TabJEPA plus residual-flow model."""

from __future__ import annotations

import torch
from torch import nn

from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.device import random_uniform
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
        # The predictor fits conditional uncertainty; the generation head reads
        # actual target latents. A third head provides direct online-encoder
        # supervision without moving the generation head toward non-EMA latents.
        separate = bool(model_config.get("separate_decoder_heads", False))
        self.predictor_decoder = (
            HeterogeneousDecoder(schema, preprocessor, model_config) if separate else None
        )
        self.clean_decoder = (
            HeterogeneousDecoder(schema, preprocessor, model_config) if separate else None
        )
        # Zero preserves the objective of configurations saved in older checkpoints.
        self.clean_reconstruction_weight = float(
            model_config.get("clean_reconstruction_weight", 0.0)
        )
        if self.clean_reconstruction_weight < 0:
            raise ValueError("clean_reconstruction_weight must be nonnegative")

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
        predictor_decoder = self.predictor_decoder or self.decoder
        predicted_loss = predictor_decoder.loss(predicted, values, states, selection=target_mask)
        target_loss = self.decoder.loss(
            target, values, states,
            selection=None if self.predictor_decoder is not None else target_mask,
        )
        losses = {
            "jepa": self.jepa.jepa_loss(predicted, target, target_mask),
            "decode_numeric": predicted_loss.numeric + target_loss.numeric,
            "decode_categorical": predicted_loss.categorical + target_loss.categorical,
            "missing": predicted_loss.missing + target_loss.missing,
            "constraint": predictor_decoder.constraint_penalty(predicted),
        }
        if self.clean_reconstruction_weight > 0:
            # Unlike the detached EMA branch, this path teaches the value tokenizer
            # and encoder to preserve the detail the generative decoder must recover.
            clean, _ = self.jepa.encode_online(values, states)
            clean_decoder = self.clean_decoder or self.decoder
            clean_loss = clean_decoder.loss(clean[:, 1:], values, states)
            weight = self.clean_reconstruction_weight
            losses["decode_numeric"] = losses["decode_numeric"] + weight * clean_loss.numeric
            losses["decode_categorical"] = (
                losses["decode_categorical"] + weight * clean_loss.categorical
            )
            losses["missing"] = losses["missing"] + weight * clean_loss.missing
        if diagnostics:
            # A pooled decoder loss hid whether prediction, EMA reconstruction,
            # or the new online reconstruction path was actually improving.
            for prefix, terms in (("predictor", predicted_loss), ("target", target_loss)):
                losses[f"{prefix}_decode_numeric"] = terms.numeric.detach()
                losses[f"{prefix}_decode_categorical"] = terms.categorical.detach()
            if self.clean_reconstruction_weight > 0:
                losses["clean_decode_numeric"] = clean_loss.numeric.detach()
                losses["clean_decode_categorical"] = clean_loss.categorical.detach()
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

        Legacy configs share a decoder between masked predictions and EMA targets.
        With separate heads, masked predictions train the predictor decoder, all
        clean EMA targets train the generation decoder, and optional clean online
        reconstruction trains an auxiliary decoder and the online value encoder.
        Generation always uses the EMA-space decoder. Separating these objectives
        keeps the clean path's gradients out of the generative decoder while still
        teaching the encoder to preserve recoverable values.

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
        refinement_rounds: int = 0,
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
            values,
            states,
            condition_mask,
            flow_steps,
            generator=generator,
            refinement_rounds=refinement_rounds,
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
        refinement_rounds: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Complete rows while preserving the cells selected by ``condition_mask``.

        ``values`` and ``states`` contain encoded condition values. Unselected cells
        may contain placeholders; they are hidden from the context encoder. The mask
        may differ by row, which also makes this the low-level imputation API.

        ``refinement_rounds`` re-decodes the generated cells in passes, each pass
        conditioned on the concrete values the other passes produced. See
        :meth:`_refine` for why that is the lever that matters for cross-column
        structure; ``0`` keeps the single-pass behaviour.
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
        if refinement_rounds < 0:
            raise ValueError("refinement_rounds must be nonnegative")

        target_mask = ~condition_mask
        if not bool(target_mask.any()):
            return values.clone(), states.clone()
        sampled_values, sampled_states = self._sample_once(
            values,
            states,
            condition_mask,
            flow_steps,
            support_values,
            support_states,
            support_mask,
            categorical_allowed,
            generator,
        )
        if refinement_rounds == 0:
            return sampled_values, sampled_states
        return self._refine(
            sampled_values,
            sampled_states,
            target_mask,
            flow_steps,
            support_values,
            support_states,
            support_mask,
            categorical_allowed,
            generator,
            refinement_rounds,
        )

    @torch.no_grad()
    def _refine(
        self,
        sampled_values: torch.Tensor,
        sampled_states: torch.Tensor,
        target_mask: torch.Tensor,
        flow_steps: int,
        support_values: torch.Tensor | None,
        support_states: torch.Tensor | None,
        support_mask: torch.Tensor | None,
        categorical_allowed: dict[int, torch.Tensor] | None,
        generator: torch.Generator | None,
        rounds: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Re-decode the generated cells in passes, each conditioned on the others.

        This is aimed at the one defect that survived every other change: across five
        runs the synthetic data retained only ~65% of the association strength of the
        pairs that carry real structure, while marginal fidelity, detection and utility
        all improved to near-real. The mechanism is decoding, not the flow.
        ``HeterogeneousDecoder.sample`` draws every column independently given its
        embedding, so whatever per-column entropy is left after the flow enters the row
        as *independent* noise -- and independent noise across columns is exactly what
        dilutes a correlation. The flow-steps sweep isolated this: statistical
        association improves with integration accuracy, a hard functional dependency
        does not move at all.

        Conditioning on realized values is the fix, and the model was already trained
        for it. The masking curriculum spends most of its steps on partially observed
        rows, so re-encoding a half-built row is the *best*-trained regime the model
        has, not an extrapolation. Target cells are partitioned into ``rounds`` groups
        per row; each pass hides one group, re-encodes everything else as context, and
        re-samples. Every generated cell therefore ends up drawn conditioned on
        concrete values for roughly ``(rounds - 1) / rounds`` of the row.

        This is pseudo-Gibbs, not Gibbs: the per-column conditionals come from one
        jointly trained model but are not guaranteed mutually consistent, so more
        rounds do not converge to a well-defined joint. Two to four passes are the
        useful range, and the cost is one extra flow integration per pass.
        """

        assignment = random_uniform(
            tuple(sampled_values.shape), sampled_values.device, generator
        )
        groups = (assignment * rounds).long().clamp_(max=rounds - 1)
        placeholders = self._placeholder_cells(target_mask, support_mask)
        for round_index in range(rounds):
            resample = target_mask & (groups == round_index)
            if not bool(resample.any()):
                continue
            # Everything not being re-sampled is context: the caller's conditions, the
            # constraint engine's forced cells, and whatever the earlier passes
            # produced. Forced cells are deliberately included -- their values are
            # already in ``sampled_values``, so treating them as context is free
            # information. (The overlap check that would reject this lives in
            # ``sample_conditional``, which validates the caller's arguments, not here.)
            round_condition = ~resample & ~placeholders
            round_values = torch.where(
                resample, torch.zeros_like(sampled_values), sampled_values
            )
            round_states = torch.where(
                resample,
                torch.full_like(sampled_states, int(ValueState.ARTIFICIAL_MASK)),
                sampled_states,
            )
            refreshed_values, refreshed_states = self._sample_once(
                round_values,
                round_states,
                round_condition,
                flow_steps,
                support_values,
                support_states,
                support_mask,
                categorical_allowed,
                generator,
            )
            sampled_values = torch.where(resample, refreshed_values, sampled_values)
            sampled_states = torch.where(resample, refreshed_states, sampled_states)
        return sampled_values, sampled_states

    def _placeholder_cells(
        self,
        target_mask: torch.Tensor,
        support_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Cells holding a placeholder rather than a value, which must never be context.

        The decoder does not draw a reconstructed derived column -- its value comes from
        its source after decoding -- so during sampling that cell holds the encoded
        zero it was initialized with. Feeding it back as observed context is a false
        signal, and a strong one: on Adult the untouched cell decodes to
        ``education-num = 10``, and because ``education`` is a bijection of it the
        refinement passes rewrote ``education`` to match. ``Some-college`` went from 23%
        of rows to 59% at two rounds and 78% at four, against a real 22%, taking that
        column's marginal quality from 0.95 to 0.71 and 0.55.

        Hiding these cells costs nothing: a derived column is a deterministic function of
        its source, so it carries no information the source does not already carry. It
        would in fact be *wrong* to supply the correct value here -- the source could then
        be recovered from it exactly, and a re-sampled source would be pinned to the value
        the previous pass produced instead of being free to move.

        A derived cell the caller supplied, or one the constraint engine forced, holds a
        real value and stays context.
        """

        reconstructed = getattr(self.decoder, "reconstructed", frozenset())
        if not reconstructed:
            return torch.zeros_like(target_mask)
        columns = torch.zeros(
            (1, target_mask.shape[1]), dtype=torch.bool, device=target_mask.device
        )
        columns[0, sorted(reconstructed)] = True
        placeholders = target_mask & columns
        if support_mask is not None:
            placeholders = placeholders & ~support_mask
        return placeholders

    @torch.no_grad()
    def _sample_once(
        self,
        values: torch.Tensor,
        states: torch.Tensor,
        condition_mask: torch.Tensor,
        flow_steps: int,
        support_values: torch.Tensor | None,
        support_states: torch.Tensor | None,
        support_mask: torch.Tensor | None,
        categorical_allowed: dict[int, torch.Tensor] | None,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One encode, predict, flow-sample and decode pass. Validation is the caller's."""

        target_mask = ~condition_mask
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
            target_mask=target_mask,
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
