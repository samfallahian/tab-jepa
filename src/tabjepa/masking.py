"""Per-row masking curriculum for JEPA and conditional generation."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tabjepa.schema import DatasetSchema, ValueState


@dataclass(frozen=True)
class MaskingConfig:
    all_mask_probability: float = 0.10
    single_target_probability: float = 0.15
    group_mask_probability: float = 0.15
    rare_target_probability: float = 0.05
    minimum_random_mask_rate: float = 0.10
    maximum_random_mask_rate: float = 0.90


class MaskSampler:
    def __init__(self, schema: DatasetSchema, config: MaskingConfig):
        self.schema = schema
        self.config = config
        groups: dict[str, list[int]] = {}
        for index, feature in enumerate(schema.features):
            for group in feature.relationship_groups:
                groups.setdefault(group, []).append(index)
        self.groups = tuple(tuple(indices) for indices in groups.values() if indices)
        self.discrete_indices = tuple(
            index for index, feature in enumerate(schema.features) if feature.is_discrete
        )

    def sample(self, values: torch.Tensor) -> torch.Tensor:
        """Return a boolean target mask with at least one target per row."""

        batch_size, column_count = values.shape
        device = values.device
        result = torch.zeros((batch_size, column_count), dtype=torch.bool, device=device)
        mode = torch.rand(batch_size, device=device)
        all_threshold = self.config.all_mask_probability
        single_threshold = all_threshold + self.config.single_target_probability
        group_threshold = single_threshold + self.config.group_mask_probability
        rare_threshold = group_threshold + self.config.rare_target_probability

        for row in range(batch_size):
            draw = float(mode[row])
            if draw < all_threshold:
                result[row] = True
            elif draw < single_threshold:
                index = int(torch.randint(column_count, (1,), device=device))
                result[row, index] = True
            elif draw < group_threshold and self.groups:
                group_index = int(torch.randint(len(self.groups), (1,), device=device))
                result[row, list(self.groups[group_index])] = True
            elif draw < rare_threshold and self.discrete_indices:
                # Prefer a categorical value from the high end of its fitted ID space.
                # Frequency-aware IDs can replace this heuristic without changing the API.
                candidates = torch.as_tensor(self.discrete_indices, device=device)
                candidate_values = values[row, candidates]
                chosen = int(candidates[torch.argmax(candidate_values)])
                result[row, chosen] = True
            else:
                low = self.config.minimum_random_mask_rate
                high = self.config.maximum_random_mask_rate
                rate = low + (high - low) * float(torch.rand((), device=device))
                result[row] = torch.rand(column_count, device=device) < rate
                if not bool(result[row].any()):
                    index = int(torch.randint(column_count, (1,), device=device))
                    result[row, index] = True
        return result


def corrupt_for_context(
    values: torch.Tensor,
    states: torch.Tensor,
    target_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    corrupted_values = values.clone()
    corrupted_states = states.clone()
    corrupted_values[target_mask] = 0.0
    corrupted_states[target_mask] = int(ValueState.ARTIFICIAL_MASK)
    return corrupted_values, corrupted_states
