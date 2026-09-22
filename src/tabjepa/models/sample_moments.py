"""Optional sample-level flow objectives in the frozen decoder's coordinates.

No whitening, paired denoising target, or gradient through the representation.
Reference moments come exclusively from training rows. U-statistic corrections
remove the sample-variance penalty implicit in naive squared moment matching.
"""

from __future__ import annotations

from copy import deepcopy

import torch

from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.models.decoders import HeterogeneousDecoder


def moment_errors(
    samples: torch.Tensor, mean: torch.Tensor, second: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unbiased entrywise squared first/second moment errors to a fixed reference.

    The result may be negative on a finite batch. Do not clamp it: that would
    reintroduce bias. Center inputs on a *fixed* reference mean for covariance
    matching; centering each sampled batch changes the estimator.
    """
    rows = len(samples)
    if rows < 2:
        raise ValueError("sample moment losses require at least two generated rows")
    average = samples.mean(0)
    square = samples.square()
    product = samples.T @ samples / rows
    mean_error = (average - mean).square() - (square.mean(0) - average.square()) / (rows - 1)
    second_error = (product - second).square() - (
        square.T @ square / rows - product.square()
    ) / (rows - 1)
    return mean_error, second_error


class DecoderMomentLoss:
    """Match decoder distributions across columns and readout covariance within them.

    Probability blocks include missingness. Products of blocks from different
    columns are expected contingency tables because decoder draws are independent
    given the joint latent row. Numeric blocks use integrated encoded bins, so the
    same objective covers categorical/categorical and categorical/numeric pairs.

    Readout coordinates use one scalar per column, never an inverse covariance or
    per-eigenvector scaling. Matching their full second moment can detect a change
    of covariance orientation even when every latent coordinate has equal variance.
    """

    def __init__(
        self, decoder: HeterogeneousDecoder, reference: torch.Tensor, bins: int = 16,
    ):
        if len(reference) < 2:
            raise ValueError("decoder moment reference requires at least two training rows")
        self.decoder = deepcopy(decoder).eval().requires_grad_(False)
        self.bins = bins
        with torch.no_grad():
            probabilities, readouts = self.features(reference)
            if not probabilities:
                raise ValueError("decoder moment loss requires a non-reconstructed column")
            self.columns = len(probabilities)
            joined = torch.cat(probabilities, dim=-1)
            self.mean = joined.mean(0)
            self.second = joined.T @ joined / len(joined)
            self.pair_mask = torch.ones_like(self.second)
            offset = 0
            for block in probabilities:
                size = block.shape[-1]
                self.pair_mask[offset:offset + size, offset:offset + size] = 0
                offset += size
            self.readout_reference = []
            for block in readouts:
                location = block.mean(0)
                centered = block - location
                # Normalize total readout energy, without magnifying null axes.
                scale = centered.square().sum(-1).mean().sqrt().clamp_min(0.05)
                normalized = centered / scale
                covariance = normalized.T @ normalized / len(normalized)
                self.readout_reference.append((location, scale, covariance))

    def features(self, hidden: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        probabilities, readouts = [], []
        offset = TabularPreprocessor.CATEGORY_OFFSET
        for column, feature in enumerate(self.decoder.schema.features):
            if column in self.decoder.reconstructed:
                continue
            token = hidden[:, column]
            head = self.decoder.value_heads[column]
            if feature.is_numeric:
                probability = head.bin_probabilities(
                    token, self.decoder.zero_values[column], self.bins,
                )
                logits, means, log_scales, *atom = head.distribution_parameters(token)
                # Common logit offsets never affect the distribution.
                readout = torch.cat((logits - logits.mean(-1, keepdim=True),
                                     means, log_scales, *(x[:, None] for x in atom)), dim=-1)
            else:
                logits = head(token)[:, offset:]
                probability = logits.softmax(-1)
                readout = logits - logits.mean(-1, keepdim=True)
            if feature.nullable:
                missing_logit = self.decoder.missing_heads[column](token)
                missing = missing_logit.sigmoid()
                probability = torch.cat(((1 - missing) * probability, missing), dim=-1)
                readout = torch.cat((readout, missing_logit), dim=-1)
            probabilities.append(probability)
            readouts.append(readout)
        return probabilities, readouts

    def __call__(self, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        probabilities, readouts = self.features(hidden)
        joined = torch.cat(probabilities, dim=-1)
        marginal, joint = moment_errors(joined, self.mean, self.second)
        # Sum within each contingency table, then average over column pairs:
        # large-cardinality columns should not dilute every other pair's signal.
        joint_loss = marginal.sum() / self.columns + (joint * self.pair_mask).sum() / max(
            self.columns * (self.columns - 1), 1,
        )
        readout_losses = []
        for block, (location, scale, covariance) in zip(
            readouts, self.readout_reference, strict=True,
        ):
            normalized = (block - location) / scale
            first, second = moment_errors(normalized, torch.zeros_like(location), covariance)
            readout_losses.append(first.sum() + second.sum())
        return {"sample_joint": joint_loss, "sample_readout": torch.stack(readout_losses).mean()}

    @torch.no_grad()
    def diagnostics(self, hidden: torch.Tensor) -> dict[str, float]:
        """Plug-in errors for reporting, not the bias-corrected training loss."""
        probabilities, readouts = self.features(hidden)
        joined = torch.cat(probabilities, dim=-1)
        second = joined.T @ joined / len(joined)
        joint_error = ((second - self.second).square() * self.pair_mask).sum() / max(
            self.columns * (self.columns - 1), 1,
        )
        errors, ratios = [], []
        for block, (location, scale, covariance) in zip(
            readouts, self.readout_reference, strict=True,
        ):
            normalized = (block - location) / scale
            empirical = normalized.T @ normalized / len(normalized)
            errors.append((empirical - covariance).square().sum())
            variance = covariance.diag()
            active = variance > 1e-6
            if bool(active.any()):
                ratio = normalized.var(0, unbiased=False)[active] / variance[active]
                ratios.append(0.5 * ratio.clamp_min(1e-12).log().mean())
        result = {
            "decoder_joint_error": float(joint_error),
            "decoder_readout_moment_error": float(torch.stack(errors).mean()),
        }
        if ratios:
            result["decoder_readout_std_ratio"] = float(torch.stack(ratios).mean().exp())
        return result
