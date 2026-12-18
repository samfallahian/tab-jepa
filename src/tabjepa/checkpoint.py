"""Checkpoint serialization for complete preprocessing and model reconstruction."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tabjepa.config import run_input_path
from tabjepa.data.csv_loader import load_csv_dataset
from tabjepa.data.metadata import load_metadata
from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.device import configure_matmul_precision, resolve_device
from tabjepa.matching import PredictiveMatcher
from tabjepa.models.jepa import PredictiveEncoder
from tabjepa.models.model import RepresentationModel

CURRENT_FORMAT = 4


def source_sha256(path: Path) -> str:
    """Fingerprint the source bytes, including row order, for split reconstruction."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(
    path: str | Path,
    model: RepresentationModel,
    preprocessor: TabularPreprocessor,
    relationship_matrix: np.ndarray,
    config: dict[str, Any],
    split: dict[str, Any] | None = None,
) -> Path:
    """Persist everything needed to reconstruct the model and reproduce its split.

    ``split`` records the exact row indices the model was trained, validated, and
    held out on. Without it there is no way to tell, after the fact, which rows a
    checkpoint has already seen -- and evaluating synthetic data against rows the
    generator was trained on inflates every fidelity metric. ``tabjepa-evaluate``
    reads it back to refuse a reference file that overlaps training data.
    """

    checkpoint_path = Path(path).expanduser().resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    clean_config = {key: value for key, value in config.items() if not key.startswith("_")}
    payload: dict[str, Any] = {
        "format_version": CURRENT_FORMAT,
        "architecture": "predictive_matching",
        "predictor_state": {
            k: v for k, v in model.jepa.state_dict().items() if not k.startswith("target_")
        },
        "preprocessor": preprocessor.to_state_dict(),
        "relationship_matrix": relationship_matrix.tolist(),
        "config": clean_config,
    }
    if split is not None:
        payload["split"] = split
    torch.save(payload, checkpoint_path)
    return checkpoint_path


def _read(path):
    payload = torch.load(Path(path).expanduser().resolve(), map_location="cpu", weights_only=True)
    if (
        payload.get("format_version") != CURRENT_FORMAT
        or payload.get("architecture") != "predictive_matching"
    ):
        raise ValueError(
            f"Unsupported checkpoint format. Retrain for matching format {CURRENT_FORMAT}."
        )
    return payload


def _restore(payload, device):
    preprocessor = TabularPreprocessor.from_state_dict(payload["preprocessor"])
    relationship = torch.as_tensor(payload["relationship_matrix"], dtype=torch.float32)
    config = payload["config"]
    model = PredictiveEncoder(preprocessor.schema, preprocessor, relationship, config["model"])
    model.load_state_dict(payload["predictor_state"], strict=True)
    return model.to(device).eval().requires_grad_(False), preprocessor, config


def load_checkpoint(path, device):
    """Restore only the frozen predictor. Use load_matcher for synthesis."""
    return _restore(_read(path), device)


def verified_indices(split, rows):
    if rows != split.get("source_rows"):
        raise ValueError("Source CSV row count differs from the checkpoint")
    indices = []
    for name in ("train_indices", "validation_indices", "test_indices"):
        part = np.asarray(split.get(name, []))
        if (
            part.ndim != 1
            or not part.size
            or part.dtype.kind not in "iu"
            or part.min() < 0
            or part.max() >= rows
        ):
            raise ValueError(f"Invalid checkpoint {name}")
        indices.append(part)
    combined = np.concatenate(indices)
    if len(np.unique(combined)) != len(combined):
        raise ValueError("Checkpoint split indices must be unique and disjoint")
    return indices


def verified_source(split, source_path, metadata):
    if source_sha256(source_path) != split.get("source_sha256"):
        raise ValueError("Source CSV fingerprint differs from the checkpoint")
    if source_sha256(metadata.source_path) != split.get("metadata_sha256"):
        raise ValueError("Metadata fingerprint differs from the checkpoint")
    source = load_csv_dataset(source_path, metadata)
    return source, verified_indices(split, len(source))


def load_matcher(path, device="auto", *, source_csv=None, metadata=None):
    """Build the private donor store from verified training positions only."""
    path = Path(path).expanduser().resolve()
    payload = _read(path)
    split = payload["split"]
    data = payload["config"]["data"]
    run = path.parent.parent
    source = (
        Path(source_csv).expanduser().resolve()
        if source_csv
        else run_input_path(split["source_csv"], run)
    )
    snapshot = path.with_name("metadata.yaml")
    meta = load_metadata(
        metadata or (snapshot if snapshot.is_file() else run_input_path(data["metadata_path"], run))
    )
    frame, (indices, _, _) = verified_source(split, source, meta)
    model, pre, config = _restore(payload, resolve_device(str(device)))
    configure_matmul_precision(config.get("float32_matmul_precision"))
    if (
        pre.schema.features != meta.schema.features
        or pre.schema.constraints != meta.schema.constraints
        or pre.schema.name != meta.schema.name
    ):
        raise ValueError("Metadata does not match the checkpoint schema")
    matcher = PredictiveMatcher(
        model,
        pre,
        frame.iloc[indices],
        source_ids=indices,
        provenance={
            "checkpoint_sha256": source_sha256(path),
            "source_sha256": split["source_sha256"],
            "metadata_sha256": split["metadata_sha256"],
            "split_seed": split["seed"],
            "device": str(next(model.parameters()).device),
        },
        **config["matching"],
    )
    matcher.source_path = source
    matcher.metadata_path = meta.source_path
    return matcher
