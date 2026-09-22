"""Measure decoder moments and joint residual rank on an existing checkpoint.

Example: python scripts/diagnose_flow_moments.py --checkpoint CHECKPOINT --csv SOURCE.csv
Uses saved training/validation indices; test rows are not read into the model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tabjepa.checkpoint import load_checkpoint, load_split
from tabjepa.data.csv_loader import load_csv_dataset
from tabjepa.data.metadata import load_metadata
from tabjepa.device import resolve_device
from tabjepa.models.sample_moments import DecoderMomentLoss


def effective_rank(samples: torch.Tensor) -> float:
    """Entropy rank of centered row covariance, using the smaller Gram matrix."""
    flat = samples.flatten(1).double().cpu()
    flat = flat - flat.mean(0)
    gram = flat @ flat.T if flat.shape[0] < flat.shape[1] else flat.T @ flat
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0)
    if eigenvalues.sum() == 0:
        return 0.0
    share = eigenvalues / eigenvalues.sum()
    return float(torch.exp(-(share * share.clamp_min(1e-30).log()).sum()))


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True, help="Unchanged original training CSV")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--flow-steps", type=int, nargs="+", default=[128])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rows < 2 or any(step <= 0 for step in args.flow_steps) or args.threads < 1:
        parser.error("rows must be >= 2; flow steps and threads must be positive")
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    model, prep, _ = load_checkpoint(args.checkpoint, device)
    split = load_split(args.checkpoint)
    if not split:
        raise ValueError("diagnostics require saved training and validation indices")
    metadata = load_metadata(args.metadata)
    current_schema, saved_schema = metadata.schema.to_dict(), prep.schema.to_dict()
    for schema in (current_schema, saved_schema):
        schema["metadata"] = dict(schema["metadata"])
        schema["metadata"].pop("metadata_path", None)
    if current_schema != saved_schema:
        raise ValueError("metadata must match the checkpoint schema")
    frame = load_csv_dataset(args.csv, metadata)
    if len(frame) != split["source_rows"]:
        raise ValueError("source CSV row count differs from the checkpoint")

    def encode(name):
        indices = np.asarray(split[name])
        if indices.ndim != 1 or len(indices) < 2 or indices.min() < 0 or indices.max() >= len(frame):
            raise ValueError(f"invalid {name}")
        indices = np.random.default_rng(args.seed).permutation(indices)[:args.rows]
        table = prep.transform(frame.iloc[indices])
        return torch.from_numpy(table.values).to(device), torch.from_numpy(table.states).to(device)

    train_values, train_states = encode("train_indices")
    val_values, val_states = encode("validation_indices")
    train_hidden = model.jepa.encode_target(train_values, train_states)
    objective = DecoderMomentLoss(model.decoder, train_hidden)
    mask = torch.ones_like(val_states, dtype=torch.bool)
    memory, padding, predicted, queries, target = model._encode(val_values, val_states, mask)
    real_residual = model.flow.normalize(target - predicted)
    result = {
        "checkpoint": str(args.checkpoint), "seed": args.seed,
        "training_reference_rows": len(train_values), "validation_rows": len(val_values),
        "reference": "training oracle; validation oracle measures finite-reference mismatch",
        "validation_oracle": objective.diagnostics(target),
        "real_joint_residual_rank": effective_rank(real_residual),
        "real_column_residual_rank_median": float(np.median([
            effective_rank(real_residual[:, column]) for column in range(real_residual.shape[1])
        ])),
        "samples": {},
    }
    for steps in args.flow_steps:
        hidden = model.flow.sample(predicted, queries, memory, padding, steps,
                                   torch.Generator().manual_seed(args.seed))
        residual = model.flow.normalize(hidden - predicted)
        metrics = objective.diagnostics(hidden)
        active = real_residual.var(0, unbiased=False) > 1e-8
        metrics["latent_coordinate_std_ratio"] = float((
            residual.var(0, unbiased=False)[active] / real_residual.var(0, unbiased=False)[active]
        ).clamp_min(1e-12).log().mean().mul(0.5).exp())
        metrics["joint_residual_rank"] = effective_rank(residual)
        result["samples"][str(steps)] = metrics
        print(f"steps={steps} {json.dumps(metrics)}", flush=True)
    payload = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    print(payload)


if __name__ == "__main__":
    main()
