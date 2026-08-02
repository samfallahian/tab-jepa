"""Compute-device selection shared by training and inference."""

from __future__ import annotations

import random

import numpy as np
import torch

DEVICE_PRIORITY = ("cuda", "mps", "cpu")


def available_devices() -> dict[str, bool]:
    """Return availability for every supported compute backend."""

    mps_backend = getattr(torch.backends, "mps", None)
    return {
        "cuda": bool(torch.cuda.is_available()),
        "mps": bool(mps_backend is not None and mps_backend.is_available()),
        "cpu": True,
    }


def resolve_device(requested: str | None = "auto") -> torch.device:
    """Resolve CUDA first, then MPS, then CPU, unless a backend is required."""

    normalized = (requested or "auto").strip().lower()
    availability = available_devices()
    if normalized == "auto":
        for backend in DEVICE_PRIORITY:
            if availability[backend]:
                return torch.device(backend)
        raise RuntimeError("No supported PyTorch device is available")
    if normalized not in availability:
        choices = ", ".join(("auto", *DEVICE_PRIORITY))
        raise ValueError(f"Unknown device {requested!r}; expected one of: {choices}")
    if not availability[normalized]:
        raise RuntimeError(f"Requested PyTorch device {normalized!r} is not available")
    return torch.device(normalized)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch without forcing unsupported determinism."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
