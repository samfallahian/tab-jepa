"""Masked JEPA training with auxiliary likelihood heads."""

from __future__ import annotations

import torch
from torch import nn

from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.masking import corrupt_for_context
from tabjepa.models.decoders import HeterogeneousDecoder
from tabjepa.models.jepa import TabJEPA
from tabjepa.schema import DatasetSchema


class RepresentationModel(nn.Module):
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
        self.decoder = HeterogeneousDecoder(schema, preprocessor, model_config)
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
            target,
            values,
            states,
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
            # and encoder to preserve within-column differences.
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
        """Predict masked fields from context and reconstruct the EMA targets."""
        context = corrupt_for_context(values, states, target_mask)
        memory, padding = self.jepa.encode_online(*context, hidden_features=target_mask)
        predicted, _ = self.jepa.predict_targets(memory, padding)
        target = self.jepa.encode_target(values, states)
        return self._representation_terms(
            predicted, target, values, states, target_mask, diagnostics
        )
