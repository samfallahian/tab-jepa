"""Checkpoint serialization for complete preprocessing and model reconstruction."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.models.model import TabJEPAFlowModel

# Format 3 adds the tokenizer's learned mask embedding (a new parameter, so earlier
# weights cannot be loaded at all) and records the test split alongside train and
# validation. Refusing 1 and 2 explicitly beats letting ``load_state_dict`` fail with
# a bare missing-key error.
CURRENT_FORMAT = 3
SUPPORTED_FORMATS = (3,)


def source_sha256(path: Path) -> str:
    """Fingerprint the source bytes, including row order, for split reconstruction."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(
    path: str | Path,
    model: TabJEPAFlowModel,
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
        "model_state": model.state_dict(),
        "preprocessor": preprocessor.to_state_dict(),
        "relationship_matrix": relationship_matrix.tolist(),
        "config": clean_config,
    }
    if split is not None:
        payload["split"] = split
    torch.save(payload, checkpoint_path)
    return checkpoint_path


def load_split(path: str | Path) -> dict[str, Any] | None:
    """Return the persisted train/validation split, or ``None`` if absent.

    Version 1 checkpoints predate split persistence and always return ``None``.
    """

    payload = torch.load(
        Path(path).expanduser().resolve(), map_location="cpu", weights_only=False
    )
    split = payload.get("split")
    return dict(split) if split is not None else None


def load_checkpoint(
    path: str | Path,
    device: torch.device,
) -> tuple[TabJEPAFlowModel, TabularPreprocessor, dict[str, Any]]:
    checkpoint_path = Path(path).expanduser().resolve()
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    version = payload.get("format_version")
    if version not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported checkpoint format: {version}. Formats 1 and 2 predate the "
            "tokenizer's learned mask embedding, so their weights no longer fit the "
            "model; retrain to produce a format "
            f"{CURRENT_FORMAT} checkpoint."
        )
    preprocessor = TabularPreprocessor.from_state_dict(payload["preprocessor"])
    relationship = torch.as_tensor(payload["relationship_matrix"], dtype=torch.float32)
    config = payload["config"]
    model = TabJEPAFlowModel(
        preprocessor.schema,
        preprocessor,
        relationship,
        config["model"],
    ).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, preprocessor, config
