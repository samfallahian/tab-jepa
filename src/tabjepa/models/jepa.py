"""Online context encoder, EMA target encoder, and target-query predictor."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.models.tokenizer import TypeAwareTokenizer
from tabjepa.schema import DatasetSchema


class SetEncoder(nn.Module):
    def __init__(
        self,
        column_count: int,
        embedding_dim: int,
        layers: int,
        heads: int,
        feedforward_multiplier: int,
        dropout: float,
        relationship_matrix: torch.Tensor,
        relationship_bias_strength: float,
    ):
        super().__init__()
        self.row_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        nn.init.normal_(self.row_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=heads,
            dim_feedforward=embedding_dim * feedforward_multiplier,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=layers,
            norm=nn.LayerNorm(embedding_dim),
            enable_nested_tensor=False,
        )
        bias = torch.zeros((column_count + 1, column_count + 1), dtype=torch.float32)
        bias[1:, 1:] = relationship_matrix.float() * relationship_bias_strength
        self.register_buffer("attention_bias", bias)

    def forward(
        self,
        feature_tokens: torch.Tensor,
        hidden_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = feature_tokens.shape[0]
        row = self.row_token.expand(batch_size, -1, -1)
        inputs = torch.cat((row, feature_tokens), dim=1)
        padding = torch.zeros(inputs.shape[:2], dtype=inputs.dtype, device=inputs.device)
        if hidden_features is not None:
            padding[:, 1:].masked_fill_(hidden_features, float("-inf"))
        output = self.encoder(inputs, mask=self.attention_bias, src_key_padding_mask=padding)
        return output, padding


class JEPAPredictor(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        layers: int,
        heads: int,
        feedforward_multiplier: int,
        dropout: float,
    ):
        super().__init__()
        layer = nn.TransformerDecoderLayer(
            d_model=embedding_dim,
            nhead=heads,
            dim_feedforward=embedding_dim * feedforward_multiplier,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=layers)
        self.normalization = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        queries: torch.Tensor,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
    ) -> torch.Tensor:
        output = self.decoder(
            queries,
            memory,
            memory_key_padding_mask=memory_padding,
        )
        return self.normalization(output)


class TabJEPA(nn.Module):
    def __init__(
        self,
        schema: DatasetSchema,
        preprocessor: TabularPreprocessor,
        relationship_matrix: torch.Tensor,
        model_config: dict,
    ):
        super().__init__()
        self.schema = schema
        embedding_dim = int(model_config["embedding_dim"])
        self.embedding_dim = embedding_dim
        self.online_tokenizer = TypeAwareTokenizer(
            schema,
            preprocessor,
            embedding_dim,
            int(model_config["numerical_rbf_bins"]),
        )
        encoder_arguments = {
            "column_count": len(schema.features),
            "embedding_dim": embedding_dim,
            "layers": int(model_config["context_layers"]),
            "heads": int(model_config["attention_heads"]),
            "feedforward_multiplier": int(model_config["feedforward_multiplier"]),
            "dropout": float(model_config["dropout"]),
            "relationship_matrix": relationship_matrix,
            "relationship_bias_strength": float(
                model_config.get("relationship_bias_strength", 0.0)
            ),
        }
        self.online_encoder = SetEncoder(**encoder_arguments)
        self.target_tokenizer = copy.deepcopy(self.online_tokenizer)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        self.predictor = JEPAPredictor(
            embedding_dim=embedding_dim,
            layers=int(model_config["predictor_layers"]),
            heads=int(model_config["attention_heads"]),
            feedforward_multiplier=int(model_config["feedforward_multiplier"]),
            dropout=float(model_config["dropout"]),
        )
        self._freeze_target()

    def train(self, mode: bool = True) -> TabJEPA:
        super().train(mode)
        # EMA targets must remain deterministic even while the online path trains.
        self.target_tokenizer.eval()
        self.target_encoder.eval()
        return self

    def _freeze_target(self) -> None:
        for module in (self.target_tokenizer, self.target_encoder):
            module.requires_grad_(False)

    def encode_online(
        self,
        values: torch.Tensor,
        states: torch.Tensor,
        hidden_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.online_tokenizer(values, states)
        return self.online_encoder(tokens, hidden_features)

    @torch.no_grad()
    def encode_target(self, values: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        tokens = self.target_tokenizer(values, states)
        encoded, _ = self.target_encoder(tokens, hidden_features=None)
        return encoded[:, 1:]

    def predict_targets(
        self,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        queries = self.online_tokenizer.query_tokens(memory.shape[0], memory.device)
        return self.predictor(queries, memory, memory_padding), queries

    @staticmethod
    def jepa_loss(
        predicted: torch.Tensor,
        target: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> torch.Tensor:
        cosine = 1.0 - F.cosine_similarity(predicted, target.detach(), dim=-1)
        return cosine[target_mask].mean()

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        for online_module, target_module in (
            (self.online_tokenizer, self.target_tokenizer),
            (self.online_encoder, self.target_encoder),
        ):
            for online_parameter, target_parameter in zip(
                online_module.parameters(), target_module.parameters(), strict=True
            ):
                target_parameter.data.mul_(momentum).add_(
                    online_parameter.data, alpha=1.0 - momentum
                )
