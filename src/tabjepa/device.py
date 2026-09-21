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
    """Resolve CUDA first, then MPS, then CPU, unless a backend is required.

    An explicit CUDA index (``cuda:1``) is accepted so two runs can be placed on
    two GPUs by hand. ``scripts/run_benchmarks.sh --gpus`` does not need this: it
    pins each worker with ``CUDA_VISIBLE_DEVICES``, so every process still sees a
    single device named ``cuda``. Both routes exist because the first is the one
    you reach for at a shell and the second is the one that cannot go wrong --
    with ``CUDA_VISIBLE_DEVICES`` there is no index left to get out of step with a
    tensor allocated elsewhere.
    """

    normalized = (requested or "auto").strip().lower()
    availability = available_devices()
    if normalized == "auto":
        for backend in DEVICE_PRIORITY:
            if availability[backend]:
                return torch.device(backend)
        raise RuntimeError("No supported PyTorch device is available")
    backend, _, index = normalized.partition(":")
    if backend not in availability:
        choices = ", ".join(("auto", *DEVICE_PRIORITY))
        raise ValueError(f"Unknown device {requested!r}; expected one of: {choices}")
    if not availability[backend]:
        raise RuntimeError(f"Requested PyTorch device {backend!r} is not available")
    if not index:
        return torch.device(backend)
    if backend != "cuda":
        raise ValueError(f"Device index is only supported for cuda; got {requested!r}")
    if not index.isdigit():
        raise ValueError(f"Device index must be a non-negative integer; got {requested!r}")
    count = torch.cuda.device_count()
    if int(index) >= count:
        raise RuntimeError(
            f"Requested {requested!r} but only {count} CUDA device(s) are visible. "
            "Note that CUDA_VISIBLE_DEVICES renumbers devices from 0."
        )
    return torch.device(f"cuda:{int(index)}")


def configure_matmul_precision(precision: str | None) -> str:
    """Set float32 matmul precision, returning what was applied.

    ``highest`` is PyTorch's default and keeps true fp32 matmuls. ``high`` enables
    TF32 on Ampere and later, which is where most of the speed on an H200 is: the
    model is small (11M parameters over ~30 tokens per row), so a training step is
    dominated by kernel-launch and Python overhead rather than arithmetic, and the
    arithmetic that remains runs at fp32 rates by default. Measured on run
    20260917: 46 ms per step for a batch of 256 on an H200, against roughly 17 ms of
    ideal fp32 work and 3 ms of ideal TF32 work.

    This is deliberately **not** enabled by default. It changes numerics, so a run
    with it on is not bit-comparable with the existing run chain, and that is a
    decision for whoever is comparing runs rather than a default.
    """

    allowed = {"highest", "high", "medium"}
    resolved = (precision or "highest").strip().lower()
    if resolved not in allowed:
        raise ValueError(
            f"float32_matmul_precision must be one of {sorted(allowed)}; got {precision!r}"
        )
    torch.set_float32_matmul_precision(resolved)
    return resolved


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch without forcing unsupported determinism.

    Seeding alone does **not** make a CUDA run bit-reproducible. Measured on two
    runs of identical source and configuration at seed 42: ``magic_gamma`` and
    ``california_housing`` (one discrete column each) reproduced every epoch
    exactly, while ``adult``, ``online_shoppers`` and ``bank_marketing`` (9-10
    discrete columns) diverged from the first epoch, ending 0.6, 5.6 and 9.1
    points apart in association retention. See :func:`configure_determinism` and
    the reproducibility section of the README.
    """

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


def configure_determinism(enabled: bool) -> bool:
    """Ask PyTorch for deterministic kernels, returning whether it was requested.

    ``warn_only=True`` deliberately: several ops this model uses have no
    deterministic CUDA implementation, and a hard failure mid-run is worse than a
    warning plus a nearly-reproducible run. Expect it to be slower, and expect
    warnings rather than silence -- they name the ops that remain nondeterministic,
    which is useful information rather than noise.

    This is off by default because the benchmark numbers in the repository were
    produced without it, and turning it on changes kernel selection and therefore
    the numbers. Turn it on when a comparison needs to be exactly repeatable;
    otherwise prefer replicates with ``--training-seed``.
    """

    if not enabled:
        return False
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return True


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
