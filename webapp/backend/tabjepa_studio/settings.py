"""Runtime settings, read once from environment variables.

Every knob has a default that works from a fresh clone, so ``uvicorn`` can be started
with no configuration at all. See ``webapp/README.md`` for the full table.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# webapp/backend/tabjepa_studio/settings.py -> repository root is three levels up.
REPO_ROOT = Path(__file__).resolve().parents[3]


def _paths(value: str | None, default: list[Path]) -> list[Path]:
    if not value:
        return default
    return [Path(item).expanduser().resolve() for item in value.split(os.pathsep) if item.strip()]


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    value = int(raw)
    if value <= 0:
        raise ValueError(f"{name} must be positive; got {value}")
    return value


@dataclass(frozen=True)
class Settings:
    # Directories scanned (recursively) for TabJEPA checkpoints.
    model_dirs: list[Path] = field(default_factory=list)
    # Where job results (CSV, summaries, masks) are persisted.
    jobs_dir: Path = REPO_ROOT / "webapp" / "backend" / ".studio-jobs"
    # ``auto`` | ``cuda`` | ``mps`` | ``cpu`` -- same vocabulary as the CLIs.
    device: str = "auto"
    # Upper bound on rows per generation job and per imputation upload.
    max_rows: int = 200_000
    # Rows handed to the model per call. Bounds peak memory and sets progress granularity.
    chunk_rows: int = 2_048
    # Loaded models kept in memory (each is ~45 MB of weights plus activations).
    model_cache_size: int = 2
    # Maximum accepted upload size in megabytes.
    max_upload_mb: int = 200
    # Built frontend served at ``/`` when present (``npm run build`` output).
    frontend_dist: Path = REPO_ROOT / "webapp" / "frontend" / "dist"
    cors_origins: list[str] = field(default_factory=list)


def load_settings() -> Settings:
    cors = os.environ.get("TABJEPA_STUDIO_CORS", "http://localhost:5173,http://127.0.0.1:5173")
    return Settings(
        model_dirs=_paths(os.environ.get("TABJEPA_MODEL_DIRS"), [REPO_ROOT / "artifacts"]),
        jobs_dir=Path(
            os.environ.get("TABJEPA_STUDIO_JOBS_DIR", str(REPO_ROOT / "webapp" / "backend" / ".studio-jobs"))
        ).expanduser().resolve(),
        device=os.environ.get("TABJEPA_DEVICE", "auto"),
        max_rows=_int("TABJEPA_STUDIO_MAX_ROWS", 200_000),
        chunk_rows=_int("TABJEPA_STUDIO_CHUNK_ROWS", 2_048),
        model_cache_size=_int("TABJEPA_STUDIO_MODEL_CACHE", 2),
        max_upload_mb=_int("TABJEPA_STUDIO_MAX_UPLOAD_MB", 200),
        frontend_dist=Path(
            os.environ.get("TABJEPA_STUDIO_FRONTEND", str(REPO_ROOT / "webapp" / "frontend" / "dist"))
        ).expanduser().resolve(),
        cors_origins=[item.strip() for item in cors.split(",") if item.strip()],
    )
