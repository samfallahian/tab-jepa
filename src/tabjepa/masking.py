"""Per-row masking curriculum for JEPA and conditional generation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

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
        column_count = len(schema.features)
        self.column_count = column_count
        groups: dict[str, list[int]] = {}
        for index, feature in enumerate(schema.features):
            for group in feature.relationship_groups:
                groups.setdefault(group, []).append(index)
        self.groups = tuple(tuple(indices) for indices in groups.values() if indices)
        self.discrete_indices = tuple(
            index for index, feature in enumerate(schema.features) if feature.is_discrete
        )
        group_matrix = torch.zeros((len(self.groups), column_count), dtype=torch.bool)
        for row, indices in enumerate(self.groups):
            group_matrix[row, list(indices)] = True
        self._group_matrix = group_matrix
        self._discrete_columns = torch.as_tensor(list(self.discrete_indices), dtype=torch.long)
        self._cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

    def _lookups(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._cache.get(device)
        if cached is None:
            cached = (self._group_matrix.to(device), self._discrete_columns.to(device))
            self._cache[device] = cached
        return cached

    def sample(
        self,
        values: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Return a boolean target mask with at least one target per row.

        Fully vectorized: the previous per-row Python loop read scalars back from
        device tensors, forcing one host-device synchronization per row on the
        training critical path. Pass ``generator`` (created on ``values.device``)
        for reproducible masks, which is what validation needs to make its metrics
        comparable across epochs and runs.
        """

        batch_size, column_count = values.shape
        if column_count != self.column_count:
            raise ValueError(
                f"values has {column_count} columns; schema declares {self.column_count}"
            )
        device = values.device
        group_matrix, discrete_columns = self._lookups(device)

        def random_uniform(*shape: int) -> torch.Tensor:
            return torch.rand(*shape, device=device, generator=generator)

        def random_columns() -> torch.Tensor:
            indices = torch.randint(
                column_count, (batch_size,), device=device, generator=generator
            )
            return F.one_hot(indices, column_count).bool()

        config = self.config
        all_threshold = config.all_mask_probability
        single_threshold = all_threshold + config.single_target_probability
        group_threshold = single_threshold + config.group_mask_probability
        rare_threshold = group_threshold + config.rare_target_probability

        mode = random_uniform(batch_size)
        use_all = mode < all_threshold
        use_single = ~use_all & (mode < single_threshold)
        remaining = ~use_all & ~use_single
        # An empty group or discrete set makes that branch fall through to the
        # next one, matching the short-circuit behaviour of the original chain.
        if self.groups:
            use_group = remaining & (mode < group_threshold)
        else:
            use_group = torch.zeros_like(remaining)
        remaining = remaining & ~use_group
        if self.discrete_indices:
            use_rare = remaining & (mode < rare_threshold)
        else:
            use_rare = torch.zeros_like(remaining)

        # The random-rate branch is the default; the others overwrite it.
        rate = config.minimum_random_mask_rate + (
            config.maximum_random_mask_rate - config.minimum_random_mask_rate
        ) * random_uniform(batch_size, 1)
        result = random_uniform(batch_size, column_count) < rate

        result = torch.where(use_single.unsqueeze(1), random_columns(), result)
        if self.groups:
            chosen_groups = torch.randint(
                len(self.groups), (batch_size,), device=device, generator=generator
            )
            result = torch.where(use_group.unsqueeze(1), group_matrix[chosen_groups], result)
        if self.discrete_indices:
            # Prefer a categorical value from the high end of its fitted ID space.
            # Frequency-aware IDs can replace this heuristic without changing the API.
            rarest = discrete_columns[values[:, discrete_columns].argmax(dim=1)]
            result = torch.where(
                use_rare.unsqueeze(1), F.one_hot(rarest, column_count).bool(), result
            )
        result = result | use_all.unsqueeze(1)

        empty = ~result.any(dim=1)
        return torch.where(empty.unsqueeze(1), random_columns(), result)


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
