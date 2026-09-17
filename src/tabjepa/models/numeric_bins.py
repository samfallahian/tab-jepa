"""Likelihood intervals for the rounded outputs of a fitted numeric transform."""

from __future__ import annotations

import torch
from torch import nn

from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.schema import FeatureSpec


class NumericOutputBins(nn.Module):
    """Map a target to the encoded interval that decodes to the same output.

    These are fixed preprocessing quantities, not learned parameters. Buffers are
    rebuilt from the checkpoint's preprocessor and follow the model's device, so
    training does not need a CPU round trip for every numeric column and batch.
    """

    def __init__(self, preprocessor: TabularPreprocessor, feature: FeatureSpec):
        super().__init__()
        precision = feature.effective_decimal_places
        if precision is None:
            raise ValueError("output bins require declared numeric precision")
        self.factor = 10.0 ** precision
        self.log_transform = feature.transform.startswith("log1p")
        self.lower = feature.lower
        self.upper = feature.upper
        base, encoded = preprocessor.numeric_transform_knots(feature.name)
        self.register_buffer("base_knots", torch.as_tensor(base, dtype=torch.float32),
                             persistent=False)
        self.register_buffer("encoded_knots", torch.as_tensor(encoded, dtype=torch.float32),
                             persistent=False)

    @staticmethod
    def _interpolate(value: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        value = value.clamp(x[0], x[-1])
        index = torch.searchsorted(x, value.contiguous(), right=True).clamp(1, x.numel() - 1)
        width = (x[index] - x[index - 1]).clamp_min(torch.finfo(x.dtype).tiny)
        fraction = (value - x[index - 1]) / width
        return y[index - 1] + fraction * (y[index] - y[index - 1])

    def _decode(self, target: torch.Tensor) -> torch.Tensor:
        base = self._interpolate(target, self.encoded_knots, self.base_knots)
        raw = base.sign() * base.abs().expm1() if self.log_transform else base
        rounded = torch.round(raw * self.factor) / self.factor
        if self.lower is not None:
            rounded = rounded.clamp_min(self.lower)
        if self.upper is not None:
            rounded = rounded.clamp_max(self.upper)
        return rounded

    def _encode(self, raw: torch.Tensor) -> torch.Tensor:
        base = raw.sign() * raw.abs().log1p() if self.log_transform else raw
        return self._interpolate(base, self.base_knots, self.encoded_knots)

    @torch.no_grad()
    def contains_atom(self, target: torch.Tensor, atom: float) -> torch.Tensor:
        """Whether the target and a point mass have the same rounded/clipped output."""
        return self._decode(target.float()) == self._decode(target.new_tensor(atom).float())

    @torch.no_grad()
    def forward(self, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Encoded targets are float32 in the data pipeline, including under AMP.
        output = self._decode(target.float())
        lower_raw = output - 0.5 / self.factor
        upper_raw = output + 0.5 / self.factor
        # Clipping happens AFTER rounding. Non-grid bounds pool whole rounded
        # values, e.g. a lower bound 2.3 pools integers <= 2, up to raw 2.5.
        if self.lower is not None:
            boundary = (torch.floor(output * self.factor) + 0.5) / self.factor
            upper_raw = torch.where(output <= self.lower, boundary, upper_raw)
        if self.upper is not None:
            boundary = (torch.ceil(output * self.factor) - 0.5) / self.factor
            lower_raw = torch.where(output >= self.upper, boundary, lower_raw)
        lower, upper = self._encode(lower_raw), self._encode(upper_raw)
        # Include the constant tails beyond the fitted grid, including tied
        # maxima whose last encoded knot is below 1 and constant columns.
        endpoints = self._decode(target.new_tensor([-1.0, 1.0]).float())
        lower = torch.where(output <= endpoints[0], -torch.ones_like(lower), lower)
        upper = torch.where(output >= endpoints[1], torch.ones_like(upper), upper)
        return lower, upper
