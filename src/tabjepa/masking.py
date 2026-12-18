"""Per-row masking curriculum for JEPA and conditional generation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.schema import DatasetSchema, ValueState


@dataclass(frozen=True)
class MaskingConfig:
    prefix_probability: float = 0.0
    all_mask_probability: float = 0.10
    single_target_probability: float = 0.15
    group_mask_probability: float = 0.15
    rare_target_probability: float = 0.05
    minimum_random_mask_rate: float = 0.10
    maximum_random_mask_rate: float = 0.90


class MaskSampler:
    def __init__(
        self,
        schema: DatasetSchema,
        config: MaskingConfig,
        preprocessor: TabularPreprocessor | None = None,
        blocks: list[list[str]] | None = None,
    ):
        self.schema = schema
        self.config = config
        column_count = len(schema.features)
        self.column_count = column_count
        blocks = blocks or [[name] for name in schema.column_names]
        order = {name: i for i, block in enumerate(blocks) for name in block}
        self.block_index = torch.tensor([order[name] for name in schema.column_names])
        self.block_count = len(blocks)
        probabilities = [
            config.prefix_probability,
            config.all_mask_probability,
            config.single_target_probability,
            config.group_mask_probability,
            config.rare_target_probability,
        ]
        if min(probabilities) < 0 or sum(probabilities) > 1.0000001:
            raise ValueError("Mask probabilities must be nonnegative and sum to at most 1")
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
        self._rarity = self._build_rarity(schema, preprocessor)
        self._cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _build_rarity(
        self,
        schema: DatasetSchema,
        preprocessor: TabularPreprocessor | None,
    ) -> torch.Tensor:
        """A ``(discrete columns, ids)`` table scoring how rare each category is.

        The rare-target branch is supposed to mask an *uncommon* categorical value, and
        it used to pick the column whose encoded id was largest. That only works when
        ids are assigned by descending frequency, which happens for a learned
        vocabulary but not for a declared one: ``metadata/adult.yaml`` declares
        ``sex: [Female, Male]``, so the largest id was ``Male`` -- the majority class,
        the exact opposite of the intent. Scoring on fitted frequency makes the
        intent explicit and correct for both cases.

        Without a preprocessor the table is empty and ``sample`` falls back to the old
        id-magnitude heuristic, which keeps the sampler usable on its own.
        """

        if preprocessor is None or not self.discrete_indices:
            return torch.zeros((0, 0))
        widths = [
            preprocessor.cardinality(schema.features[index].name) for index in self.discrete_indices
        ]
        rarity = torch.zeros((len(self.discrete_indices), max(widths)))
        for row, index in enumerate(self.discrete_indices):
            name = schema.features[index].name
            frequencies = preprocessor.category_frequencies(name)
            for offset, frequency in enumerate(frequencies):
                # Missing and unknown ids keep a score of zero: they are never the
                # interesting target.
                rarity[row, offset + TabularPreprocessor.CATEGORY_OFFSET] = 1.0 - frequency
        return rarity

    def _lookups(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cached = self._cache.get(device)
        if cached is None:
            cached = (
                self._group_matrix.to(device),
                self._discrete_columns.to(device),
                self._rarity.to(device),
            )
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
        group_matrix, discrete_columns, rarity = self._lookups(device)

        def random_uniform(*shape: int) -> torch.Tensor:
            return torch.rand(*shape, device=device, generator=generator)

        def random_columns() -> torch.Tensor:
            indices = torch.randint(column_count, (batch_size,), device=device, generator=generator)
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
            candidate_values = values[:, discrete_columns]
            if rarity.numel():
                ids = candidate_values.long().clamp_(0, rarity.shape[1] - 1)
                columns = torch.arange(rarity.shape[0], device=device).unsqueeze(0)
                score = rarity[columns, ids]
            else:
                # No fitted frequencies available: fall back to id magnitude, which is
                # rarity-ordered only for learned vocabularies.
                score = candidate_values
            # Prefer lower column indices for ties between rare categories.
            tiebreak = (
                torch.arange(score.shape[1], device=device, dtype=score.dtype)
                * torch.finfo(score.dtype).eps
                * 8.0
            )
            rarest = discrete_columns[(score - tiebreak).argmax(dim=1)]
            result = torch.where(
                use_rare.unsqueeze(1), F.one_hot(rarest, column_count).bool(), result
            )
        result = result | use_all.unsqueeze(1)

        if config.prefix_probability:
            # Hide a whole suffix. A companion can never reveal the next block.
            start = torch.randint(
                min(1, self.block_count - 1),
                self.block_count,
                (batch_size, 1),
                device=device,
                generator=generator,
            )
            suffix = self.block_index.to(device)[None, :] >= start
            result = torch.where((mode >= 1 - config.prefix_probability)[:, None], suffix, result)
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
