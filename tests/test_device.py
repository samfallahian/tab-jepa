from __future__ import annotations

import pytest

from tabjepa import device as device_module


def test_auto_device_priority_prefers_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        device_module, "available_devices", lambda: {"cuda": True, "mps": True, "cpu": True}
    )
    assert device_module.resolve_device("auto").type == "cuda"


def test_auto_device_priority_uses_mps_before_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        device_module, "available_devices", lambda: {"cuda": False, "mps": True, "cpu": True}
    )
    assert device_module.resolve_device("auto").type == "mps"


def test_explicit_unavailable_device_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        device_module, "available_devices", lambda: {"cuda": False, "mps": False, "cpu": True}
    )
    with pytest.raises(RuntimeError, match="not available"):
        device_module.resolve_device("cuda")


def test_cuda_index_is_accepted_and_bounds_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two runs on two GPUs by hand. The benchmark runner does not use this --
    it pins each worker with CUDA_VISIBLE_DEVICES -- but a shell does."""

    monkeypatch.setattr(
        device_module, "available_devices", lambda: {"cuda": True, "mps": False, "cpu": True}
    )
    monkeypatch.setattr(device_module.torch.cuda, "device_count", lambda: 2)

    resolved = device_module.resolve_device("cuda:1")

    assert resolved.type == "cuda" and resolved.index == 1
    assert device_module.resolve_device("cuda").index is None
    with pytest.raises(RuntimeError, match="only 2 CUDA device"):
        device_module.resolve_device("cuda:2")
    with pytest.raises(ValueError, match="only supported for cuda"):
        device_module.resolve_device("cpu:0")
    with pytest.raises(ValueError, match="non-negative integer"):
        device_module.resolve_device("cuda:first")


def test_matmul_precision_defaults_to_full_fp32_and_validates() -> None:
    """TF32 is opt-in: it changes numerics, so it is not something a run picks up
    silently just by moving to a newer GPU."""

    import torch

    original = torch.get_float32_matmul_precision()
    try:
        assert device_module.configure_matmul_precision(None) == "highest"
        assert torch.get_float32_matmul_precision() == "highest"
        assert device_module.configure_matmul_precision("HIGH ") == "high"
        assert torch.get_float32_matmul_precision() == "high"
        with pytest.raises(ValueError, match="float32_matmul_precision"):
            device_module.configure_matmul_precision("tf32")
    finally:
        torch.set_float32_matmul_precision(original)
