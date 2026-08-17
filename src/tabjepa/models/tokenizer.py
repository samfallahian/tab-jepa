"""Type-aware per-column tokenization."""

from __future__ import annotations

import math

import torch
from torch import nn

from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.schema import DatasetSchema, FeatureKind, ValueState


class RBFNumericalEmbedding(nn.Module):
    def __init__(self, output_dim: int, bins: int):
        super().__init__()
        self.register_buffer("centers", torch.linspace(-1.0, 1.0, bins))
        spacing = 2.0 / max(1, bins - 1)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / max(spacing, 1e-3))))
        self.projection = nn.Linear(bins + 1, output_dim)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        distance = values.unsqueeze(-1) - self.centers
        features = torch.exp(-0.5 * (distance * self.log_scale.exp()) ** 2)
        return self.projection(torch.cat((values.unsqueeze(-1), features), dim=-1))


class TypeAwareTokenizer(nn.Module):
    def __init__(
        self,
        schema: DatasetSchema,
        preprocessor: TabularPreprocessor,
        embedding_dim: int,
        numerical_rbf_bins: int,
    ):
        super().__init__()
        self.schema = schema
        self.embedding_dim = embedding_dim
        self.column_embedding = nn.Embedding(len(schema.features), embedding_dim)
        self.type_embedding = nn.Embedding(len(FeatureKind), embedding_dim)
        self.state_embedding = nn.Embedding(len(ValueState), embedding_dim)
        kind_to_id = {kind: index for index, kind in enumerate(FeatureKind)}
        self.register_buffer(
            "type_ids",
            torch.as_tensor([kind_to_id[feature.kind] for feature in schema.features]),
        )
        value_modules: list[nn.Module] = []
        for feature in schema.features:
            if feature.is_numeric:
                value_modules.append(RBFNumericalEmbedding(embedding_dim, numerical_rbf_bins))
            elif feature.is_discrete:
                value_modules.append(
                    nn.Embedding(preprocessor.cardinality(feature.name), embedding_dim)
                )
            else:
                raise NotImplementedError(feature.kind.value)
        self.value_modules = nn.ModuleList(value_modules)
        # A dedicated value token for cells that have no value. The encoded scale puts
        # the median of every numeric column at exactly 0.0, and both the missing
        # placeholder (`preprocessing.py`) and the masking sentinel
        # (`corrupt_for_context`) write 0.0 -- so an absent cell arrived at the
        # encoder carrying the RBF embedding of its column's *median*, a strong and
        # entirely spurious "this is a typical value" signal that the network had to
        # learn to subtract. The state embedding marked the cell, but the value
        # channel contradicted it. This also removes the hidden dependency on 0.0
        # being a benign sentinel.
        self.absent_embedding = nn.Parameter(torch.zeros(embedding_dim))
        nn.init.normal_(self.absent_embedding, std=0.02)
        self.normalization = nn.LayerNorm(embedding_dim)

    def forward(self, values: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        batch_size, column_count = values.shape
        if column_count != len(self.schema.features):
            raise ValueError("Input column count does not match schema")
        column_ids = torch.arange(column_count, device=values.device)
        base = self.column_embedding(column_ids) + self.type_embedding(self.type_ids)
        base = base.unsqueeze(0).expand(batch_size, -1, -1)
        outputs = []
        for index, feature in enumerate(self.schema.features):
            if feature.is_numeric:
                value_embedding = self.value_modules[index](values[:, index])
            else:
                value_embedding = self.value_modules[index](values[:, index].long())
            outputs.append(value_embedding)
        value_tokens = torch.stack(outputs, dim=1)
        absent = states != int(ValueState.OBSERVED)
        value_tokens = torch.where(
            absent.unsqueeze(-1), self.absent_embedding.to(value_tokens.dtype), value_tokens
        )
        return self.normalization(base + value_tokens + self.state_embedding(states))

    def query_tokens(self, batch_size: int, device: torch.device) -> torch.Tensor:
        column_ids = torch.arange(len(self.schema.features), device=device)
        masked_state = torch.full_like(column_ids, int(ValueState.ARTIFICIAL_MASK))
        tokens = (
            self.column_embedding(column_ids)
            + self.type_embedding(self.type_ids)
            + self.state_embedding(masked_state)
        )
        return self.normalization(tokens).unsqueeze(0).expand(batch_size, -1, -1)
