"""FastAPI application: REST endpoints for the TabJEPA Studio GUI.

Run with ``uvicorn tabjepa_studio.api:app --port 8000`` from ``webapp/backend``.
All dataset knowledge comes from the checkpoints; see ``webapp/README.md``.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from tabjepa_studio.conditions import ConditionError, check_condition_frame, parse_generation
from tabjepa_studio.csv_inspect import prepare_imputation, read_csv_upload
from tabjepa_studio.engine import Engine
from tabjepa_studio.jobs import Job, JobManager, RunOptions
from tabjepa_studio.jsonutil import frame_rows, jsonable
from tabjepa_studio.reference import Reference
from tabjepa_studio.registry import ModelEntry, ModelRegistry
from tabjepa_studio.schema_view import describe_schema
from tabjepa_studio.settings import load_settings

settings = load_settings()
registry = ModelRegistry(settings.model_dirs)
engine = Engine(settings.device, settings.model_cache_size)
jobs = JobManager(settings.jobs_dir, engine, settings.chunk_rows)
_references: dict[tuple[str, float], Reference] = {}
_reference_lock = threading.Lock()

app = FastAPI(title="TabJEPA Studio", version="0.1.0")
if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )


# ----------------------------------------------------------------- helpers
def _entry(model_id: str) -> ModelEntry:
    try:
        entry = registry.get(model_id)
    except KeyError:
        raise HTTPException(404, f"unknown model {model_id!r}") from None
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    if entry.header.get("format_version") not in (3,):  # type: ignore[union-attr]
        raise HTTPException(
            422,
            f"checkpoint format {entry.header.get('format_version')} is not supported by this tabjepa version",  # type: ignore[union-attr]
        )
    return entry


def _cache_key(entry: ModelEntry) -> tuple[str, float]:
    # Keyed on the file's mtime too: retraining in place keeps the path (and so the id)
    # but must not keep serving the old weights, preprocessor or reference.
    return entry.id, entry.modified


def _reference(entry: ModelEntry) -> Reference:
    key = _cache_key(entry)
    with _reference_lock:
        cached = _references.get(key)
        if cached is None:
            for stale in [item for item in _references if item[0] == entry.id]:
                _references.pop(stale)
            cached = Reference(registry.preprocessor(entry), entry.path, entry.header.get("split"))  # type: ignore[union-attr]
            _references[key] = cached
        return cached


def _defaults(entry: ModelEntry, kind: str) -> dict[str, int]:
    sampling = entry.header["config"].get("sampling", {})  # type: ignore[index]
    return {
        "flow_steps": int(sampling.get("flow_steps", 32)),
        # Mirrors the CLIs: tabjepa-sample uses sampling.refinement_rounds from the
        # checkpoint config; tabjepa-impute does not pass it (library default 0).
        "refinement_rounds": int(sampling.get("refinement_rounds", 0)) if kind == "generate" else 0,
    }


def _options(entry: ModelEntry, kind: str, payload: dict[str, Any] | None) -> RunOptions:
    try:
        return RunOptions.parse(payload, _defaults(entry, kind))
    except ValueError as error:
        raise HTTPException(422, str(error)) from None


def _loader(entry: ModelEntry):
    key = "{}:{}".format(*_cache_key(entry))
    return lambda: engine.load(key, entry.path)


def _new_job(entry: ModelEntry, kind: str, params: dict[str, Any]) -> Job:
    schema = entry.header["preprocessor"]["schema"]  # type: ignore[index]
    return Job(
        id=JobManager.new_id(),
        kind=kind,
        model_id=entry.id,
        model_label=entry.label,
        dataset=str(schema.get("name")),
        params=jsonable(params),
    )


async def _read_upload(file: UploadFile) -> bytes:
    limit = settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"file exceeds the {settings.max_upload_mb} MB upload limit")
    return data


def _json_field(raw: str | None, name: str) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise HTTPException(422, f"{name} is not valid JSON: {error}") from None
    if not isinstance(value, dict):
        raise HTTPException(422, f"{name} must be a JSON object")
    return value


def _na_values(options: dict[str, Any]) -> list[str]:
    raw = options.get("na_values") or []
    if isinstance(raw, str):
        raw = [item for item in raw.split(",")]
    return [str(item) for item in raw if str(item) != ""]


# ------------------------------------------------------------------ system
@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "device": engine.device_info(),
        "model_dirs": [str(path) for path in settings.model_dirs],
        "jobs_dir": str(settings.jobs_dir),
        "loaded_models": engine.loaded_keys(),
        "limits": {
            "max_rows": settings.max_rows,
            "chunk_rows": settings.chunk_rows,
            "max_upload_mb": settings.max_upload_mb,
        },
    }


# ------------------------------------------------------------------ models
@app.get("/api/models")
def list_models(refresh: bool = False) -> list[dict[str, Any]]:
    del refresh  # every call rescans; the flag exists for explicit client refreshes
    return jsonable([entry.summary() for entry in registry.scan()])


@app.get("/api/models/{model_id}")
def get_model(model_id: str) -> dict[str, Any]:
    entry = _entry(model_id)
    preprocessor = registry.preprocessor(entry)
    description = describe_schema(entry.summary(), preprocessor, _reference(entry))
    description["defaults"] = {
        "generate": _defaults(entry, "generate"),
        "impute": _defaults(entry, "impute"),
        "seed": 17,
        "max_rejection_attempts": 10,
    }
    description["limits"] = {"max_rows": settings.max_rows, "max_upload_mb": settings.max_upload_mb}
    return jsonable(description)


# -------------------------------------------------------------- generation
@app.post("/api/models/{model_id}/generate")
def generate(model_id: str, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    entry = _entry(model_id)
    preprocessor = registry.preprocessor(entry)
    try:
        spec = parse_generation(preprocessor, payload, settings.max_rows)
    except ConditionError as error:
        raise HTTPException(422, str(error)) from None
    options = _options(entry, "generate", payload.get("options"))  # 422 unless an object
    params = {
        "strategy": spec.strategy,
        "add_scenario_column": spec.add_scenario_column,
        "total_rows": spec.total_rows,
        "scenarios": [
            {"name": item.name, "rows": item.rows, "conditions": [c.describe() for c in item.conditions]}
            for item in spec.scenarios
        ],
        "request": payload,
        "options": options.__dict__,
    }
    job = _new_job(entry, "generate", params)
    work = jobs.generation_work(loaded_fn=_loader(entry), spec=spec, options=options, reference=_reference(entry))
    return jobs.submit(job, work).brief()


@app.post("/api/models/{model_id}/generate/conditions-csv")
async def generate_from_csv(
    model_id: str,
    file: UploadFile = File(...),
    options: str | None = Form(None),
) -> dict[str, Any]:
    entry = _entry(model_id)
    preprocessor = registry.preprocessor(entry)
    parsed = _json_field(options, "options")
    data = await _read_upload(file)

    def prepare():
        frame = read_csv_upload(data, _na_values(parsed))
        return frame, check_condition_frame(preprocessor, frame, settings.max_rows)

    try:
        frame, warnings = await run_in_threadpool(prepare)
    except (ConditionError, ValueError) as error:
        raise HTTPException(422, str(error)) from None
    run = _options(entry, "generate", parsed)
    params = {
        "file": file.filename,
        "rows": len(frame),
        "conditioned_columns": list(frame.columns),
        "options": run.__dict__,
        "na_values": _na_values(parsed),
    }
    job = _new_job(entry, "generate_csv", params)
    job.warnings = list(warnings)
    work = jobs.condition_csv_work(loaded_fn=_loader(entry), conditions=frame, options=run, reference=_reference(entry))
    return jobs.submit(job, work).brief()


# -------------------------------------------------------------- imputation
def _prepare(preprocessor: Any, data: bytes, parsed: dict[str, Any]):
    frame = read_csv_upload(data, _na_values(parsed))
    if len(frame) > settings.max_rows:
        raise ValueError(f"the CSV has {len(frame):,} rows; the server limit is {settings.max_rows:,}")
    observed = parsed.get("observed_null_columns") or []
    if isinstance(observed, str):
        observed = [item for item in observed.split(",")]
    return frame, prepare_imputation(
        preprocessor,
        frame,
        observed_null_columns=[str(item) for item in observed],
        invalid_policy=str(parsed.get("invalid_policy", "error")),
        extra_columns=str(parsed.get("extra_columns", "keep")),
    )


@app.post("/api/models/{model_id}/impute/inspect")
async def inspect_imputation(
    model_id: str,
    file: UploadFile = File(...),
    options: str | None = Form(None),
) -> dict[str, Any]:
    entry = _entry(model_id)
    preprocessor = registry.preprocessor(entry)
    parsed = _json_field(options, "options")
    data = await _read_upload(file)
    try:
        # CPU-bound parsing and checks run off the event loop so job polling stays live.
        frame, prepared = await run_in_threadpool(_prepare, preprocessor, data, parsed)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    preview = frame.head(10)
    report = dict(prepared.report)
    report["preview"] = {"columns": list(map(str, preview.columns)), "rows": frame_rows(preview)}
    report["file"] = file.filename
    return jsonable(report)


@app.post("/api/models/{model_id}/impute")
async def run_imputation(
    model_id: str,
    file: UploadFile = File(...),
    options: str | None = Form(None),
) -> dict[str, Any]:
    entry = _entry(model_id)
    preprocessor = registry.preprocessor(entry)
    parsed = _json_field(options, "options")
    data = await _read_upload(file)
    try:
        _frame, prepared = await run_in_threadpool(_prepare, preprocessor, data, parsed)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    if not prepared.report["can_run"]:
        raise HTTPException(422, "; ".join(prepared.report["errors"]))
    try:
        completions = int(parsed.get("completions_per_row", 1))
    except (TypeError, ValueError):
        raise HTTPException(422, "completions_per_row must be an integer") from None
    if not 1 <= completions <= 1000:
        raise HTTPException(422, "completions_per_row must be between 1 and 1000")
    if prepared.report["rows"] * completions > settings.max_rows:
        raise HTTPException(
            422,
            f"{prepared.report['rows']:,} rows x {completions} completions exceeds the server limit of {settings.max_rows:,} rows",
        )
    run = _options(entry, "impute", parsed)
    params = {
        "file": file.filename,
        "rows": prepared.report["rows"],
        "target_cells": prepared.report["target_cells"],
        "completions_per_row": completions,
        "observed_null_columns": parsed.get("observed_null_columns") or [],
        "invalid_policy": parsed.get("invalid_policy", "error"),
        "extra_columns": parsed.get("extra_columns", "keep"),
        "na_values": _na_values(parsed),
        "options": run.__dict__,
    }
    job = _new_job(entry, "impute", params)
    job.warnings = list(prepared.report["warnings"])
    work = jobs.imputation_work(
        loaded_fn=_loader(entry), prepared=prepared, completions=completions, options=run, reference=_reference(entry)
    )
    return jobs.submit(job, work).brief()


# -------------------------------------------------------------------- jobs
def _job(job_id: str) -> Job:
    try:
        return jobs.get(job_id)
    except KeyError:
        raise HTTPException(404, f"unknown job {job_id!r}") from None


@app.get("/api/jobs")
def list_jobs(model_id: str | None = None) -> list[dict[str, Any]]:
    return [job.brief() for job in jobs.list() if model_id is None or job.model_id == model_id]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    return _job(job_id).public()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    _job(job_id)
    return jobs.cancel(job_id).brief()


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict[str, Any]:
    _job(job_id)
    try:
        jobs.delete(job_id)
    except ValueError as error:
        raise HTTPException(409, str(error)) from None
    return {"deleted": job_id}


@app.get("/api/jobs/{job_id}/rows")
def job_rows(
    job_id: str,
    table: str = Query("result", pattern="^(result|uncertainty)$"),
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=1000),
    sort: str | None = None,
    desc: bool = False,
) -> dict[str, Any]:
    _job(job_id)
    try:
        return jobs.page(job_id, table=table, offset=offset, limit=limit, sort=sort, descending=desc)
    except KeyError:
        raise HTTPException(404, f"job {job_id} has no {table} table") from None
    except ValueError as error:
        raise HTTPException(409, str(error)) from None


@app.get("/api/jobs/{job_id}/download")
def download(job_id: str, table: str = Query("result", pattern="^(result|uncertainty)$")) -> FileResponse:
    job = _job(job_id)
    try:
        path = jobs.file(job_id, table)
    except KeyError:
        raise HTTPException(404, f"job {job_id} has no {table} table") from None
    except ValueError as error:
        raise HTTPException(409, str(error)) from None
    suffix = "" if table == "result" else "-uncertainty"
    name = f"{job.dataset}-{job.kind}-{job.id}{suffix}.csv"
    return FileResponse(path, media_type="text/csv", filename=name)


@app.exception_handler(Exception)
async def _unhandled(_request: Any, error: Exception) -> JSONResponse:  # pragma: no cover
    return JSONResponse(status_code=500, content={"detail": f"{type(error).__name__}: {error}"})


# ------------------------------------------------------------ static files
if settings.frontend_dist.is_dir() and (settings.frontend_dist / "index.html").is_file():
    app.mount("/", StaticFiles(directory=Path(settings.frontend_dist), html=True), name="frontend")
