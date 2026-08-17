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
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        # ``torch.manual_seed`` does not reach the MPS generator, so without this a
        # seeded run is not reproducible on the backend this project actually uses.
        torch.mps.manual_seed(seed)


def random_uniform(
    shape: tuple[int, ...],
    device: torch.device,
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Uniform draw that honours an explicit generator on any backend.

    A ``torch.Generator`` is bound to a device, and the reproducible choice is a CPU
    generator: it behaves identically everywhere, which a CUDA or MPS generator does
    not. Draws therefore happen on the generator's device and move afterwards.
    """

    draw_device = device if generator is None else generator.device
    drawn = torch.rand(shape, device=draw_device, dtype=dtype, generator=generator)
    return drawn.to(device)


def random_normal(
    shape: tuple[int, ...],
    device: torch.device,
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Standard normal draw that honours an explicit generator on any backend."""

    draw_device = device if generator is None else generator.device
    drawn = torch.randn(shape, device=draw_device, dtype=dtype, generator=generator)
    return drawn.to(device)


def random_categorical(
    probabilities: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """One index per row, sampled from ``probabilities``.

    ``torch.multinomial`` accepts a generator; ``torch.distributions.Categorical`` does
    not, which is the only reason the latter was ever used here.
    """

    target_device = probabilities.device
    if generator is not None and generator.device.type != target_device.type:
        probabilities = probabilities.to(generator.device)
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(-1).to(target_device)
