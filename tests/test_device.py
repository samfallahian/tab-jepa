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
