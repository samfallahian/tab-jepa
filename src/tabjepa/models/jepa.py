"""Online context encoder, EMA target encoder, and target-query predictor."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.models.initialization import initialize_transformer_layers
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
        independent_init: bool = False,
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
        if independent_init:
            initialize_transformer_layers(self.encoder.layers)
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
        independent_init: bool = False,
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
        if independent_init:
            initialize_transformer_layers(self.decoder.layers)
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


class PredictiveEncoder(nn.Module):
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
            "independent_init": bool(model_config.get("independent_transformer_init", False)),
            "relationship_matrix": relationship_matrix,
            "relationship_bias_strength": float(
                model_config.get("relationship_bias_strength", 0.0)
            ),
        }
        self.online_encoder = SetEncoder(**encoder_arguments)
        self.predictor = JEPAPredictor(
            embedding_dim=embedding_dim,
            layers=int(model_config["predictor_layers"]),
            heads=int(model_config["attention_heads"]),
            feedforward_multiplier=int(model_config["feedforward_multiplier"]),
            dropout=float(model_config["dropout"]),
            independent_init=bool(model_config.get("independent_transformer_init", False)),
        )

    def encode_online(
        self,
        values: torch.Tensor,
        states: torch.Tensor,
        hidden_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.online_tokenizer(values, states)
        return self.online_encoder(tokens, hidden_features)

    def predict_targets(
        self,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        queries = self.online_tokenizer.query_tokens(memory.shape[0], memory.device)
        return self.predictor(queries, memory, memory_padding), queries


class TabJEPA(PredictiveEncoder):
    """Training adds a frozen teacher updated by exponential moving average."""

    def __init__(self, schema, preprocessor, relationship_matrix, model_config):
        super().__init__(schema, preprocessor, relationship_matrix, model_config)
        self.target_tokenizer = copy.deepcopy(self.online_tokenizer)
        self.target_encoder = copy.deepcopy(self.online_encoder)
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
            module.eval()

    @torch.no_grad()
    def encode_target(self, values: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        tokens = self.target_tokenizer(values, states)
        encoded, _ = self.target_encoder(tokens, hidden_features=None)
        return encoded[:, 1:]

    @staticmethod
    def jepa_loss(
        predicted: torch.Tensor,
        target: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> torch.Tensor:
        cosine = 1.0 - F.cosine_similarity(predicted, target.detach(), dim=-1)
        return cosine[target_mask].mean()

    @staticmethod
    @torch.no_grad()
    def collapse_diagnostics(
        target: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Instrumentation for representation collapse on the EMA target branch.

        The objective is a bare cosine distance to an EMA target: no variance
        term, no covariance term, no target centering. The architectural
        safeguards (predictor asymmetry, stop-gradient, EMA) are the right ones,
        but a *partial* collapse shows up only as a suspiciously low ``jepa``
        number, which is indistinguishable from success. These two statistics
        separate the cases.

        ``target_std`` is the mean per-dimension standard deviation of the
        L2-normalized target embeddings; it trends to zero under collapse.
        ``target_rank`` is the effective rank (Roy & Vetterli): the exponential
        of the Shannon entropy of the normalized singular-value spectrum, so it
        equals the true rank for a flat spectrum and collapses toward 1 when one
        direction dominates. Both pooled statistics can be inflated by column
        identity even when every row has identical embeddings. ``target_within_std``
        instead measures variation across rows within each column. Do not impose
        a variance floor on unconditional predictor outputs: identical all-mask
        inputs correctly produce identical predictions. Value preservation belongs
        on the clean encoder path, not an impossible unconditional prediction task.
        """

        # Pooling columns can mistake fixed column identities for row variation.
        # This statistic removes each column's mean across rows first.
        normalized_rows = F.normalize(target.float(), dim=-1)
        within_std = normalized_rows.std(dim=0, unbiased=False).mean()
        selected = target[target_mask]
        if selected.shape[0] < 2:
            zero = selected.new_zeros(())
            return {"target_std": zero, "target_rank": zero, "target_within_std": within_std}
        normalized = F.normalize(selected.float(), dim=-1)
        centered = normalized - normalized.mean(dim=0, keepdim=True)
        # Singular values via the (D, D) Gram matrix, on CPU: the spectrum is what
        # matters, the matrix is small, and MPS has no linalg SVD -- computing it
        # on the training device would crash the run it is meant to instrument.
        gram = (centered.t() @ centered).cpu()
        eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0.0)
        singular = eigenvalues.sqrt()
        spectrum = singular / singular.sum().clamp_min(1e-12)
        entropy = -(spectrum * spectrum.clamp_min(1e-12).log()).sum()
        return {
            "target_std": normalized.std(dim=0).mean(),
            "target_rank": entropy.exp(),
            "target_within_std": within_std,
        }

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
