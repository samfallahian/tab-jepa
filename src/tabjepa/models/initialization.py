"""Independent initialization for PyTorch's cloned transformer layers."""

from torch import nn


def initialize_transformer_layers(layers: nn.ModuleList) -> None:
    def initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.LayerNorm)):
            module.reset_parameters()
        elif isinstance(module, nn.MultiheadAttention):
            nn.init.xavier_uniform_(module.in_proj_weight)
            if module.in_proj_bias is not None:
                nn.init.zeros_(module.in_proj_bias)

    for layer in layers:
        layer.apply(initialize)
