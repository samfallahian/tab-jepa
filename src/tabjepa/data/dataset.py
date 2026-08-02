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
