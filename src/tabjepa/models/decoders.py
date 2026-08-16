"""Type-specific likelihood heads and sampling."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.schema import DatasetSchema, ValueState


class MixtureLogisticHead(nn.Module):
    def __init__(self, embedding_dim: int, components: int, zero_inflated: bool):
        super().__init__()
        self.components = components
        self.zero_inflated = zero_inflated
        output_count = components * 3 + (1 if zero_inflated else 0)
        self.projection = nn.Linear(embedding_dim, output_count)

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
        normalized = (target.unsqueeze(-1) - means) * torch.exp(-log_scales)
        component_log_pdf = -normalized - 2.0 * F.softplus(-normalized) - log_scales
        continuous_log_prob = torch.logsumexp(
            F.log_softmax(logits, dim=-1) + component_log_pdf, dim=-1
        )
        if not self.zero_inflated:
            return -continuous_log_prob
        zero_logits = parameters[3]
        is_zero = torch.isclose(
            target,
            torch.as_tensor(zero_value, device=target.device, dtype=target.dtype),
            atol=1e-5,
        )
        zero_log_prob = -F.softplus(-zero_logits)
        nonzero_log_prob = -F.softplus(zero_logits) + continuous_log_prob
        return -torch.where(is_zero, zero_log_prob, nonzero_log_prob)

    def sample(self, hidden: torch.Tensor, zero_value: float) -> torch.Tensor:
        """Draw from the mixture truncated to the encoded range ``[-1, 1]``.

        The quantile transform makes every numeric marginal uniform on ``[-1, 1]``,
        a hard-edged distribution a smooth logistic mixture can only approximate by
        spilling mass past both edges. Clamping that spill piled it onto the two
        boundary values, and the inverse quantile map turns a boundary spike into
        the column's most extreme observed value -- which for a heavy-tailed column
        wrecks the mean and variance. Sampling from the truncated distribution by
        drawing the uniform from ``[F(-1), F(1)]`` instead redistributes that mass
        across the interior, where it belongs.
        """

        parameters = self.distribution_parameters(hidden)
        logits, means, log_scales = parameters[:3]
        components = torch.distributions.Categorical(logits=logits).sample()
        selected_means = means.gather(-1, components.unsqueeze(-1)).squeeze(-1)
        selected_log_scales = log_scales.gather(-1, components.unsqueeze(-1)).squeeze(-1)
        scale = selected_log_scales.exp()
        low = torch.sigmoid((-1.0 - selected_means) / scale)
        high = torch.sigmoid((1.0 - selected_means) / scale)
        # ``clamp_min`` guards a component whose mass lies entirely outside the
        # range; such a component degenerates to its nearest edge, as before.
        span = (high - low).clamp_min(1e-6)
        uniform = (low + span * torch.rand_like(selected_means)).clamp(1e-6, 1.0 - 1e-6)
        result = selected_means + scale * (torch.log(uniform) - torch.log1p(-uniform))
        if self.zero_inflated:
            choose_zero = torch.rand_like(result) < torch.sigmoid(parameters[3])
            result = torch.where(
                choose_zero,
                torch.as_tensor(zero_value, device=result.device, dtype=result.dtype),
                result,
            )
        return result.clamp(-1.0, 1.0)


@dataclass
class DecoderLoss:
    value: torch.Tensor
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
        value_heads: list[nn.Module] = []
        zero_values: list[float] = []
        for feature in schema.features:
            if feature.is_numeric:
                zero_inflated = bool(
                    feature.decoder and feature.decoder.startswith("zero_inflated")
                )
                value_heads.append(MixtureLogisticHead(embedding_dim, components, zero_inflated))
                zero_values.append(preprocessor.encoded_numeric_value(feature.name, 0.0))
            elif feature.is_discrete:
                value_heads.append(nn.Linear(embedding_dim, preprocessor.cardinality(feature.name)))
                zero_values.append(0.0)
            else:
                raise NotImplementedError(feature.kind.value)
        self.value_heads = nn.ModuleList(value_heads)
        self.missing_heads = nn.ModuleList([nn.Linear(embedding_dim, 1) for _ in schema.features])
        self.zero_values = tuple(zero_values)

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
        value_losses: list[torch.Tensor] = []
        missing_losses: list[torch.Tensor] = []
        for index, feature in enumerate(self.schema.features):
            selected = selection[:, index]
            if bool(selected.any()):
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
                value_losses.append(per_row[value_selected].mean())
            else:
                logits = head(hidden[:, index])
                value_losses.append(
                    F.cross_entropy(
                        logits[value_selected], target_values[value_selected, index].long()
                    )
                )
        zero = hidden.sum() * 0.0
        return DecoderLoss(
            value=torch.stack(value_losses).mean() if value_losses else zero,
            missing=torch.stack(missing_losses).mean() if missing_losses else zero,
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
                source_logits[:, : TabularPreprocessor.CATEGORY_OFFSET] = -math.inf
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
                source_logits = self.value_heads[source_index](hidden[:, source_index]).clone()
                target_logits = self.value_heads[target_index](hidden[:, target_index]).clone()
                source_logits[:, : TabularPreprocessor.CATEGORY_OFFSET] = -math.inf
                target_logits[:, : TabularPreprocessor.CATEGORY_OFFSET] = -math.inf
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
            if feature.nullable:
                missing_probability = torch.sigmoid(
                    self.missing_heads[index](hidden[:, index]).squeeze(-1)
                )
                missing = torch.rand_like(missing_probability) < missing_probability
                states[missing, index] = int(ValueState.NATURAL_MISSING)
            head = self.value_heads[index]
            if feature.is_numeric:
                values[:, index] = head.sample(hidden[:, index], self.zero_values[index])
            else:
                logits = head(hidden[:, index]).clone()
                logits[:, : TabularPreprocessor.CATEGORY_OFFSET] = -math.inf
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
                    logits.masked_fill_(~allowed, -math.inf)
                    if not bool(torch.isfinite(logits).any(dim=1).all()):
                        raise ValueError(
                            f"categorical support for {feature.name!r} is empty for some rows"
                        )
                values[:, index] = torch.distributions.Categorical(logits=logits).sample().float()
        return values, states
