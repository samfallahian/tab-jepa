"""Torch dataset wrappers for encoded heterogeneous tables."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from tabjepa.data.preprocessing import EncodedTable


class TabularTensorDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, encoded: EncodedTable):
        self.values = torch.from_numpy(encoded.values).float()
        self.states = torch.from_numpy(encoded.states).long()

    def __len__(self) -> int:
        return self.values.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.values[index], self.states[index]

    def __getitems__(
        self, indices: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather a whole batch with one advanced index.

        PyTorch's map-style fetcher calls this instead of ``__getitem__`` per row
        when it exists, so a batch of 256 costs one gather rather than 256 Python
        calls plus a ``default_collate`` stack of 512 single-row tensors. On these
        tables that overhead is a real share of the step: the encoded table is a
        few tens of megabytes of contiguous tensor and the model is small enough
        that a training step is dominated by per-step overhead, not arithmetic.

        The returned batch is already collated, so the loader must be built with
        an identity ``collate_fn`` -- :func:`tabjepa.train._loader` does that. Row
        selection and ordering are untouched: the sampler still chooses the
        indices, so a seeded run sees exactly the batches it saw before.
        """

        index = torch.as_tensor(indices, dtype=torch.long)
        return self.values[index], self.states[index]
