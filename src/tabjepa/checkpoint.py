"""Checkpoint serialization for complete preprocessing and model reconstruction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.models.model import TabJEPAFlowModel


def save_checkpoint(
    path: str | Path,
    model: TabJEPAFlowModel,
    preprocessor: TabularPreprocessor,
    relationship_matrix: np.ndarray,
    config: dict[str, Any],
) -> Path:
    checkpoint_path = Path(path).expanduser().resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    clean_config = {key: value for key, value in config.items() if not key.startswith("_")}
    torch.save(
        {
            "format_version": 1,
            "model_state": model.state_dict(),
            "preprocessor": preprocessor.to_state_dict(),
            "relationship_matrix": relationship_matrix.tolist(),
            "config": clean_config,
        },
        checkpoint_path,
    )
    return checkpoint_path


def load_checkpoint(
    path: str | Path,
    device: torch.device,
) -> tuple[TabJEPAFlowModel, TabularPreprocessor, dict[str, Any]]:
    checkpoint_path = Path(path).expanduser().resolve()
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if payload.get("format_version") != 1:
        raise ValueError(f"Unsupported checkpoint format: {payload.get('format_version')}")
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
