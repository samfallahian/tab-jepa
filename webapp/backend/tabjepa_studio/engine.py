"""The only module that touches torch: load checkpoints and call the tabjepa APIs.

Everything here is a thin wrapper around the public library functions the CLIs use
(``load_checkpoint``, ``synthesize``, ``impute``, ``complete_rows``) with the same
defaults, so a GUI run with the same seed, flow steps and refinement rounds is the same
computation as the equivalent ``tabjepa-sample`` / ``tabjepa-impute`` command -- apart
from chunking, which the job layer uses to bound memory and report progress.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class LoadedModel:
    path: Path
    model: Any
    preprocessor: Any
    config: dict[str, Any]
    device: Any


class Engine:
    def __init__(self, device: str = "auto", cache_size: int = 2):
        self.requested_device = device
        self.cache_size = cache_size
        self._cache: OrderedDict[str, LoadedModel] = OrderedDict()
        self._lock = threading.Lock()

    # ----------------------------------------------------------------- device
    def device_info(self) -> dict[str, Any]:
        try:
            from tabjepa.device import available_devices, resolve_device

            import torch

            return {
                "torch": torch.__version__,
                "available": available_devices(),
                "requested": self.requested_device,
                "resolved": str(resolve_device(self.requested_device)),
            }
        except Exception as error:  # surfaced in /api/health, never fatal
            return {"error": f"{type(error).__name__}: {error}", "requested": self.requested_device}

    # ------------------------------------------------------------------ models
    def load(self, key: str, path: Path) -> LoadedModel:
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
        from tabjepa.checkpoint import load_checkpoint
        from tabjepa.device import configure_matmul_precision, resolve_device

        device = resolve_device(self.requested_device)
        model, preprocessor, config = load_checkpoint(path, device)
        # Same as the CLIs: inherit the precision the checkpoint was trained under.
        configure_matmul_precision(config.get("float32_matmul_precision"))
        loaded = LoadedModel(path=path, model=model, preprocessor=preprocessor, config=config, device=device)
        with self._lock:
            self._cache[key] = loaded
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return loaded

    def loaded_keys(self) -> list[str]:
        with self._lock:
            return list(self._cache)

    def generator(self, seed: int) -> Any:
        """Seed exactly as the CLIs do: global RNGs plus a dedicated CPU generator."""

        import torch
        from tabjepa.device import seed_everything

        seed_everything(seed)
        return torch.Generator().manual_seed(seed)

    # --------------------------------------------------------------- sampling
    def generate(
        self,
        loaded: LoadedModel,
        *,
        conditions: dict[str, Any] | pd.DataFrame | None,
        rows: int | None,
        flow_steps: int,
        refinement_rounds: int,
        max_rejection_attempts: int,
        generator: Any,
    ) -> tuple[pd.DataFrame, Any]:
        from tabjepa.synthesis import synthesize

        return synthesize(
            loaded.model,
            loaded.preprocessor,
            flow_steps=flow_steps,
            # An empty mapping means "unconditional"; never truth-test a DataFrame.
            conditions=None if isinstance(conditions, dict) and not conditions else conditions,
            rows=rows,
            device=loaded.device,
            max_rejection_attempts=max_rejection_attempts,
            generator=generator,
            refinement_rounds=refinement_rounds,
        )

    def impute(
        self,
        loaded: LoadedModel,
        frame: pd.DataFrame,
        *,
        targets: pd.DataFrame | None,
        flow_steps: int,
        refinement_rounds: int,
        max_rejection_attempts: int,
        generator: Any,
    ) -> tuple[pd.DataFrame, Any]:
        from tabjepa.synthesis import impute

        return impute(
            loaded.model,
            loaded.preprocessor,
            frame,
            flow_steps=flow_steps,
            targets=targets,
            device=loaded.device,
            max_rejection_attempts=max_rejection_attempts,
            generator=generator,
            refinement_rounds=refinement_rounds,
        )

    def complete_rows(
        self,
        loaded: LoadedModel,
        frame: pd.DataFrame,
        *,
        completions_per_row: int,
        targets: pd.DataFrame | None,
        flow_steps: int,
        refinement_rounds: int,
        max_rejection_attempts: int,
        generator: Any,
    ) -> tuple[pd.DataFrame, pd.DataFrame, Any]:
        from tabjepa.synthesis import complete_rows

        result = complete_rows(
            loaded.model,
            loaded.preprocessor,
            frame,
            flow_steps=flow_steps,
            completions_per_row=completions_per_row,
            targets=targets,
            device=loaded.device,
            max_rejection_attempts=max_rejection_attempts,
            generator=generator,
            refinement_rounds=refinement_rounds,
        )
        return result.samples, result.uncertainty, result.report
