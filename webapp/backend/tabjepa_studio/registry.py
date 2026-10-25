"""Checkpoint discovery and lightweight metadata reads.

A checkpoint is ~45 MB, almost all of it weights. Everything the GUI needs to *describe*
a model -- schema, fitted vocabularies, numeric quantile grids, sampling defaults -- sits
in the small pickled header. ``peek_checkpoint`` reads only that header, without
materialising a single tensor and without importing torch, so listing a directory of
checkpoints is fast and the schema endpoints work before any model is loaded.

Anything that fails the fast path falls back to ``torch.load`` (see ``_torch_peek``).
"""

from __future__ import annotations

import hashlib
import io
import os
import pickle
import threading
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SUPPORTED_FORMATS = (3,)


class _HeaderUnpickler(pickle.Unpickler):
    """Unpickle a ``torch.save`` payload with every tensor replaced by ``None``.

    ``torch.save`` writes tensors as persistent references into separate zip members;
    returning ``None`` from ``persistent_load`` skips them. Torch rebuild helpers are
    stubbed for the same reason. Non-torch globals resolve normally, so the plain
    Python structures (the preprocessor state dict and config) come back intact.
    """

    def find_class(self, module: str, name: str) -> Any:  # noqa: D401
        if module == "torch" or module.startswith("torch."):
            return _discard
        return super().find_class(module, name)

    def persistent_load(self, pid: Any) -> None:
        return None


def _discard(*_args: Any, **_kwargs: Any) -> None:
    return None


def _header_peek(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        if len(members) != 1:
            raise ValueError("not a torch zip checkpoint")
        payload = _HeaderUnpickler(io.BytesIO(archive.read(members[0]))).load()
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload is not a mapping")
    return payload


def _torch_peek(path: Path) -> dict[str, Any]:
    import torch  # local: only needed for the fallback

    return torch.load(path, map_location="cpu", weights_only=False)


def peek_checkpoint(path: Path) -> dict[str, Any]:
    """Return ``{format_version, preprocessor, config, split}`` without loading weights."""

    try:
        payload = _header_peek(path)
    except Exception:  # pragma: no cover - exercised only on legacy/non-zip files
        payload = _torch_peek(path)
    if "preprocessor" not in payload or "config" not in payload:
        raise ValueError(f"{path} is not a TabJEPA checkpoint")
    return {
        "format_version": payload.get("format_version"),
        "preprocessor": payload["preprocessor"],
        "config": payload["config"],
        "split": payload.get("split") or {},
    }


def model_id_for(path: Path) -> str:
    """Stable, URL-safe id derived from the resolved checkpoint path."""

    return hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:12]


@dataclass
class ModelEntry:
    id: str
    path: Path
    root: Path
    size_bytes: int
    modified: float
    # Filled by ``peek_checkpoint``; ``None`` until first described.
    header: dict[str, Any] | None = None
    error: str | None = None
    _preprocessor: Any = field(default=None, repr=False)

    @property
    def label(self) -> str:
        try:
            return str(self.path.parent.relative_to(self.root))
        except ValueError:
            return str(self.path.parent)

    def summary(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "id": self.id,
            "label": self.label,
            "path": str(self.path),
            "root": str(self.root),
            "size_bytes": self.size_bytes,
            "modified": datetime.fromtimestamp(self.modified, tz=timezone.utc).isoformat(),
            "error": self.error,
        }
        if self.header is not None:
            schema = self.header["preprocessor"]["schema"]
            sampling = self.header["config"].get("sampling", {})
            info.update(
                {
                    "dataset": schema.get("name"),
                    "columns": len(schema.get("features", [])),
                    "format_version": self.header.get("format_version"),
                    "supported": self.header.get("format_version") in SUPPORTED_FORMATS,
                    "flow_steps": int(sampling.get("flow_steps", 32)),
                    "refinement_rounds": int(sampling.get("refinement_rounds", 0)),
                }
            )
        return info


class ModelRegistry:
    """Scan configured directories for checkpoints and cache their headers."""

    PATTERN_SUFFIX = ".pt"

    def __init__(self, roots: list[Path]):
        self.roots = [Path(root).expanduser().resolve() for root in roots]
        self._entries: dict[str, ModelEntry] = {}
        self._lock = threading.Lock()

    def scan(self) -> list[ModelEntry]:
        found: dict[str, ModelEntry] = {}
        for root in self.roots:
            if not root.is_dir():
                continue
            # ``os.walk`` does not follow symlinks, so ``artifacts/runs/latest`` does
            # not list every checkpoint twice; ids are keyed on the resolved path too.
            for directory, _dirs, files in os.walk(root):
                for name in files:
                    if not name.endswith(self.PATTERN_SUFFIX):
                        continue
                    path = (Path(directory) / name).resolve()
                    identifier = model_id_for(path)
                    if identifier in found:
                        continue
                    stat = path.stat()
                    previous = self._entries.get(identifier)
                    if previous is not None and previous.modified == stat.st_mtime:
                        found[identifier] = previous
                        continue
                    found[identifier] = ModelEntry(
                        id=identifier,
                        path=path,
                        root=root,
                        size_bytes=stat.st_size,
                        modified=stat.st_mtime,
                    )
        with self._lock:
            self._entries = found
        for entry in found.values():
            self.describe(entry)
        return sorted(
            (entry for entry in found.values() if entry.header is not None or entry.error),
            key=lambda entry: -entry.modified,
        )

    def get(self, identifier: str) -> ModelEntry:
        with self._lock:
            entry = self._entries.get(identifier)
        stale = False
        if entry is not None:
            try:
                stale = entry.path.stat().st_mtime != entry.modified  # retrained in place
            except OSError:
                stale = True  # deleted since the last scan
        if entry is None or stale:
            self.scan()
            with self._lock:
                entry = self._entries.get(identifier)
        if entry is None:
            raise KeyError(identifier)
        self.describe(entry)
        if entry.header is None:
            raise ValueError(entry.error or f"model {identifier} could not be read")
        return entry

    def describe(self, entry: ModelEntry) -> None:
        if entry.header is not None or entry.error is not None:
            return
        try:
            entry.header = peek_checkpoint(entry.path)
        except Exception as error:  # a stray .pt that is not ours
            entry.error = f"{type(error).__name__}: {error}"

    def preprocessor(self, entry: ModelEntry) -> Any:
        """Rebuild the fitted ``TabularPreprocessor`` from the header (no weights)."""

        if entry._preprocessor is None:
            from tabjepa.data.preprocessing import TabularPreprocessor

            assert entry.header is not None
            entry._preprocessor = TabularPreprocessor.from_state_dict(
                entry.header["preprocessor"]
            )
        return entry._preprocessor
