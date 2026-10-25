"""Background jobs: run generation / imputation off the request thread.

Jobs run one at a time on a single worker thread -- a model saturates the accelerator,
and a queue keeps results reproducible and memory bounded. Each job is split into
chunks of ``chunk_rows`` rows, which bounds peak memory, drives the progress bar, and
gives cancellation a place to take effect. Chunks consume one seeded generator in
order, so a job is reproducible for a fixed seed *and* chunk size.

Every job is persisted under ``jobs_dir/<id>/`` (``job.json``, ``result.csv``, a pickle
for fast paging, the imputation mask, and the uncertainty table when present), so
results survive a server restart.
"""

from __future__ import annotations

import json
import math
import shutil
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from tabjepa_studio.conditions import GenerationSpec, filter_rows, marginal_frame
from tabjepa_studio.csv_inspect import PreparedImputation
from tabjepa_studio.jsonutil import frame_rows, jsonable
from tabjepa_studio.reference import Reference
from tabjepa_studio.stats import summarize

# Filter strategy: stop after drawing this many rows per requested row.
FILTER_MAX_OVERSAMPLE = 50
FILTER_MIN_BATCH = 64
TERMINAL = ("done", "error", "cancelled")


class Cancelled(Exception):
    pass


@dataclass
class RunOptions:
    seed: int = 17
    flow_steps: int = 128
    refinement_rounds: int = 0
    max_rejection_attempts: int = 10

    @classmethod
    def parse(cls, payload: dict[str, Any] | None, defaults: dict[str, int]) -> "RunOptions":
        payload = payload or {}
        if not isinstance(payload, dict):
            raise ValueError("options must be a JSON object")

        def integer(key: str, default: int, minimum: int, maximum: int) -> int:
            raw = payload.get(key)
            if raw is None or raw == "":
                return default
            if isinstance(raw, bool):
                raise ValueError(f"{key} must be an integer")
            try:
                value = int(raw)
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be an integer") from None
            if value != float(raw) or not minimum <= value <= maximum:
                raise ValueError(f"{key} must be an integer in [{minimum}, {maximum}]")
            return value

        return cls(
            seed=integer("seed", 17, 0, 2**31 - 1),
            # 0 is honoured, as in the CLIs (``--flow-steps 0``); the library validates it.
            flow_steps=integer("flow_steps", defaults["flow_steps"], 0, 4096),
            refinement_rounds=integer("refinement_rounds", defaults["refinement_rounds"], 0, 16),
            max_rejection_attempts=integer("max_rejection_attempts", 10, 0, 100),
        )


@dataclass
class Job:
    id: str
    kind: str  # generate | generate_csv | impute
    model_id: str
    model_label: str
    dataset: str
    params: dict[str, Any]
    status: str = "queued"
    progress: float = 0.0
    message: str = "Queued"
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    constraint_report: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
    result_rows: int = 0
    result_columns: list[dict[str, Any]] = field(default_factory=list)
    has_uncertainty: bool = False
    has_mask: bool = False
    traceback: str | None = None
    cancel_requested: bool = False

    def public(self) -> dict[str, Any]:
        # The worker only ever *rebinds* attributes (never mutates a dict or list in
        # place after submission), so this copy is consistent without a lock.
        data = asdict(self)
        data.pop("cancel_requested")
        data["elapsed"] = (
            (self.finished or time.time()) - self.started if self.started is not None else None
        )
        return jsonable(data)

    def brief(self) -> dict[str, Any]:
        data = self.public()
        data.pop("summary", None)
        return data


class _ReportTotals:
    """Aggregate ``ConstraintReport`` objects across chunks."""

    def __init__(self) -> None:
        self.rows = 0
        self.before: dict[str, int] = {}
        self.after: dict[str, int] = {}
        self.repairs: dict[str, int] = {}
        self.max_attempts = 0
        self.calls = 0

    def add(self, report: Any) -> None:
        self.calls += 1
        self.rows += int(getattr(report, "rows", 0))
        for target, source in (
            (self.before, getattr(report, "violations_before_repair", {})),
            (self.after, getattr(report, "violations_after_repair", {})),
            (self.repairs, getattr(report, "repairs", {})),
        ):
            for name, count in (source or {}).items():
                target[name] = target.get(name, 0) + int(count)
        self.max_attempts = max(self.max_attempts, int(getattr(report, "rejection_attempts", 0)))

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows_drawn": self.rows,
            "model_calls": self.calls,
            "violations_before_repair": {k: v for k, v in self.before.items() if v},
            "violations_after_repair": {k: v for k, v in self.after.items() if v},
            "repairs": {k: v for k, v in self.repairs.items() if v},
            "max_rejection_attempts_used": self.max_attempts,
        }


class JobManager:
    def __init__(self, jobs_dir: Path, engine: Any, chunk_rows: int):
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.engine = engine
        self.chunk_rows = chunk_rows
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tabjepa-job")
        self._frames: OrderedDict[tuple[str, str], pd.DataFrame] = OrderedDict()
        self._sorted: OrderedDict[tuple[str, str, str, bool], np.ndarray] = OrderedDict()
        self._load_existing()

    # ------------------------------------------------------------ persistence
    def _dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def _save(self, job: Job) -> None:
        directory = self._dir(job.id)
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / "job.json.tmp"
        temporary.write_text(json.dumps(job.public(), indent=1))
        temporary.replace(directory / "job.json")

    def _load_existing(self) -> None:
        for path in sorted(self.jobs_dir.glob("*/job.json")):
            try:
                data = json.loads(path.read_text())
                data.pop("elapsed", None)
                job = Job(**{key: value for key, value in data.items() if key in Job.__dataclass_fields__})
            except Exception:
                continue
            if job.status not in TERMINAL:  # the server died mid-run
                job.status, job.error, job.message = "error", "server restarted during the job", "Interrupted"
                self._save(job)
            self._jobs[job.id] = job

    # ----------------------------------------------------------------- access
    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda job: -job.created)

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job.status == "queued":
            job.status, job.message, job.finished = "cancelled", "Cancelled", time.time()
            self._save(job)
        elif job.status == "running":
            job.cancel_requested = True
            job.message = "Cancelling..."
        return job

    def delete(self, job_id: str) -> None:
        job = self.get(job_id)
        if job.status in ("queued", "running"):
            raise ValueError("cancel the job before deleting it")
        with self._lock:
            self._jobs.pop(job_id, None)
            for key in [key for key in self._frames if key[0] == job_id]:
                self._frames.pop(key)
            for key in [key for key in self._sorted if key[0] == job_id]:
                self._sorted.pop(key)
        shutil.rmtree(self._dir(job_id), ignore_errors=True)

    def file(self, job_id: str, table: str) -> Path:
        job = self.get(job_id)
        if job.status != "done":
            raise ValueError("the job has no result yet")
        name = {"result": "result.csv", "uncertainty": "uncertainty.csv"}.get(table)
        if name is None:
            raise ValueError("table must be 'result' or 'uncertainty'")
        path = self._dir(job_id) / name
        if not path.is_file():
            raise KeyError(f"{table} for {job_id}")
        return path

    def _frame(self, job_id: str, table: str) -> pd.DataFrame:
        key = (job_id, table)
        with self._lock:
            if key in self._frames:
                self._frames.move_to_end(key)
                return self._frames[key]
        path = self._dir(job_id) / f"{table}.pkl"
        if not path.is_file():
            raise KeyError(f"{table} for {job_id}")
        frame = pd.read_pickle(path)
        with self._lock:
            self._frames[key] = frame
            while len(self._frames) > 6:
                self._frames.popitem(last=False)
        return frame

    def page(
        self,
        job_id: str,
        *,
        table: str = "result",
        offset: int = 0,
        limit: int = 50,
        sort: str | None = None,
        descending: bool = False,
    ) -> dict[str, Any]:
        job = self.get(job_id)
        if job.status != "done":
            raise ValueError("the job has no result yet")
        frame = self._frame(job_id, table)
        limit = max(1, min(int(limit), 1000))
        offset = max(0, int(offset))
        order = self._order(job_id, table, frame, sort, descending)
        positions = order[offset : offset + limit]
        window = frame.iloc[positions]
        payload: dict[str, Any] = {
            "total": int(len(frame)),
            "offset": offset,
            "limit": limit,
            "columns": list(map(str, frame.columns)),
            "row_numbers": (positions + 1).tolist(),
            "rows": frame_rows(window),
            "imputed": None,
        }
        if table == "result" and job.has_mask:
            mask, schema_columns = self._mask(job_id)
            index = {name: position for position, name in enumerate(schema_columns)}
            payload["imputed"] = [
                [bool(mask[row, index[name]]) if name in index else False for name in frame.columns]
                for row in positions
            ]
        return payload

    def _mask(self, job_id: str) -> tuple[np.ndarray, list[str]]:
        """The imputed-cell mask and the schema column order its columns follow."""

        directory = self._dir(job_id)
        columns = json.loads((directory / "mask_columns.json").read_text())
        return np.load(directory / "mask.npy", mmap_mode="r"), columns

    def _order(self, job_id: str, table: str, frame: pd.DataFrame, sort: str | None, descending: bool) -> np.ndarray:
        if not sort:
            return np.arange(len(frame))
        if sort not in frame.columns:
            raise ValueError(f"unknown sort column {sort!r}")
        key = (job_id, table, sort, descending)
        with self._lock:
            if key in self._sorted:
                return self._sorted[key]
        series = frame[sort]
        numeric = pd.to_numeric(series, errors="coerce")
        # Sort numerically when the column is numeric (including int-coded categories),
        # otherwise as text; nulls always last.
        if numeric.notna().sum() == series.notna().sum():
            values = numeric
        else:
            values = series.astype("string")
        order = values.reset_index(drop=True).sort_values(
            ascending=not descending, na_position="last", kind="stable"
        ).index.to_numpy()
        with self._lock:
            self._sorted[key] = order
            while len(self._sorted) > 16:
                self._sorted.popitem(last=False)
        return order

    # ------------------------------------------------------------- submission
    def submit(self, job: Job, work: Callable[[Job], None]) -> Job:
        with self._lock:
            self._jobs[job.id] = job
        self._save(job)
        self._executor.submit(self._run, job, work)
        return job

    @staticmethod
    def new_id() -> str:
        return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]

    def _run(self, job: Job, work: Callable[[Job], None]) -> None:
        if job.status == "cancelled":
            return
        job.status, job.started, job.message = "running", time.time(), "Loading model"
        self._save(job)
        try:
            work(job)
            job.status, job.progress, job.message = "done", 1.0, "Done"
        except Cancelled:
            job.status, job.message = "cancelled", "Cancelled"
        except Exception as error:  # every failure is reported on the job, never raised
            job.status, job.message = "error", "Failed"
            report = getattr(error, "report", None)
            detail = f"{error}"
            if report is not None and getattr(report, "unresolved_hard_violations", None):
                detail += (
                    f" -- unresolved after {report.rejection_attempts} resampling attempts. "
                    "Try relaxing the conditions or raising 'max rejection attempts'."
                )
            job.error = detail or type(error).__name__
            job.traceback = traceback.format_exc(limit=8)
        finally:
            job.finished = time.time()
            self._save(job)

    def _progress(self, job: Job, done: int, total: int, message: str) -> None:
        if job.cancel_requested:
            raise Cancelled()
        job.progress = 0.05 + 0.9 * (done / max(total, 1))
        job.message = message

    def _store(
        self,
        job: Job,
        frame: pd.DataFrame,
        *,
        uncertainty: pd.DataFrame | None = None,
        mask: np.ndarray | None = None,
        schema: Any,
    ) -> None:
        directory = self._dir(job.id)
        directory.mkdir(parents=True, exist_ok=True)
        job.message = "Writing results"
        frame.to_pickle(directory / "result.pkl")
        frame.to_csv(directory / "result.csv", index=False)
        if uncertainty is not None:
            uncertainty.to_pickle(directory / "uncertainty.pkl")
            uncertainty.to_csv(directory / "uncertainty.csv", index=False)
            job.has_uncertainty = True
        if mask is not None:
            np.save(directory / "mask.npy", mask)
            (directory / "mask_columns.json").write_text(json.dumps(list(schema.column_names)))
            job.has_mask = True
        kinds = {feature.name: feature.kind.value for feature in schema.features}
        job.result_rows = int(len(frame))
        job.result_columns = [
            {"name": str(name), "kind": kinds.get(str(name)), "modeled": str(name) in kinds}
            for name in frame.columns
        ]

    # ------------------------------------------------------------- generation
    def generation_work(
        self,
        *,
        loaded_fn: Callable[[], Any],
        spec: GenerationSpec,
        options: RunOptions,
        reference: Reference,
    ) -> Callable[[Job], None]:
        def work(job: Job) -> None:
            loaded = loaded_fn()
            preprocessor = loaded.preprocessor
            generator = self.engine.generator(options.seed)
            rng = np.random.default_rng(options.seed)
            totals = _ReportTotals()
            total_rows = spec.total_rows
            produced = 0
            frames: list[pd.DataFrame] = []
            conditioned: set[str] = set()

            def call(conditions: Any, rows: int | None) -> pd.DataFrame:
                frame, report = self.engine.generate(
                    loaded,
                    conditions=conditions,
                    rows=rows,
                    flow_steps=options.flow_steps,
                    refinement_rounds=options.refinement_rounds,
                    max_rejection_attempts=options.max_rejection_attempts,
                    generator=generator,
                )
                totals.add(report)
                return frame

            for scenario in spec.scenarios:
                conditioned.update(item.column for item in scenario.conditions)
                label = f"'{scenario.name}'" if len(spec.scenarios) > 1 else ""
                parts: list[pd.DataFrame] = []
                use_filter = spec.strategy == "filter" and scenario.set_conditions
                if not use_filter:
                    per_row = marginal_frame(scenario, preprocessor, reference, rng)
                    for start in range(0, scenario.rows, self.chunk_rows):
                        count = min(self.chunk_rows, scenario.rows - start)
                        self._progress(job, produced, total_rows, f"Generating {label} rows {start + 1:,}-{start + count:,}")
                        if per_row is None:
                            part = call(scenario.fixed or None, count)
                        else:
                            part = call(per_row.iloc[start : start + count].reset_index(drop=True), None)
                        parts.append(part)
                        produced += count
                else:
                    needed = scenario.rows
                    drawn = 0
                    acceptance = None
                    budget = max(scenario.rows * FILTER_MAX_OVERSAMPLE, FILTER_MIN_BATCH)
                    while needed > 0 and drawn < budget:
                        estimate = needed / max(acceptance or 0.25, 0.01) * 1.15
                        count = int(min(self.chunk_rows, budget - drawn, max(FILTER_MIN_BATCH, math.ceil(estimate))))
                        self._progress(
                            job,
                            produced,
                            total_rows,
                            f"Filtering {label}: kept {scenario.rows - needed:,}/{scenario.rows:,} "
                            f"(acceptance {'-' if acceptance is None else f'{acceptance:.1%}'})",
                        )
                        part = call(scenario.fixed or None, count)
                        drawn += count
                        keep = filter_rows(part, scenario.set_conditions)
                        accepted = part.loc[keep].head(needed)
                        parts.append(accepted)
                        needed -= len(accepted)
                        produced += len(accepted)
                        kept_total = scenario.rows - needed
                        acceptance = kept_total / drawn if kept_total else (0.5 / drawn)
                    if needed > 0:
                        job.warnings = job.warnings + [
                            f"Scenario '{scenario.name}': filter acceptance was "
                            f"{(scenario.rows - needed) / max(drawn, 1):.2%}; returned "
                            f"{scenario.rows - needed:,} of {scenario.rows:,} rows after {drawn:,} draws. "
                            "Use the 'marginal' strategy or widen the set conditions."
                        ]
                        total_rows -= needed
                scenario_frame = (
                    pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=preprocessor.schema.column_names)
                )
                if spec.add_scenario_column:
                    column = "scenario"
                    while column in scenario_frame.columns:
                        column = "_" + column
                    scenario_frame.insert(0, column, scenario.name)
                frames.append(scenario_frame)

            result = pd.concat(frames, ignore_index=True)
            job.message = "Computing summary"
            job.constraint_report = totals.as_dict()
            job.summary = summarize(result, preprocessor, reference, conditioned=conditioned)
            self._store(job, result, schema=preprocessor.schema)

        return work

    def condition_csv_work(
        self,
        *,
        loaded_fn: Callable[[], Any],
        conditions: pd.DataFrame,
        options: RunOptions,
        reference: Reference,
    ) -> Callable[[Job], None]:
        def work(job: Job) -> None:
            loaded = loaded_fn()
            preprocessor = loaded.preprocessor
            generator = self.engine.generator(options.seed)
            totals = _ReportTotals()
            parts = []
            for start in range(0, len(conditions), self.chunk_rows):
                chunk = conditions.iloc[start : start + self.chunk_rows].reset_index(drop=True)
                self._progress(job, start, len(conditions), f"Generating rows {start + 1:,}-{start + len(chunk):,}")
                frame, report = self.engine.generate(
                    loaded,
                    conditions=chunk,
                    rows=None,
                    flow_steps=options.flow_steps,
                    refinement_rounds=options.refinement_rounds,
                    max_rejection_attempts=options.max_rejection_attempts,
                    generator=generator,
                )
                totals.add(report)
                parts.append(frame)
            result = pd.concat(parts, ignore_index=True)
            job.message = "Computing summary"
            job.constraint_report = totals.as_dict()
            job.summary = summarize(result, preprocessor, reference, conditioned=set(conditions.columns))
            self._store(job, result, schema=preprocessor.schema)

        return work

    # ------------------------------------------------------------- imputation
    def imputation_work(
        self,
        *,
        loaded_fn: Callable[[], Any],
        prepared: PreparedImputation,
        completions: int,
        options: RunOptions,
        reference: Reference,
    ) -> Callable[[Job], None]:
        def work(job: Job) -> None:
            loaded = loaded_fn()
            preprocessor = loaded.preprocessor
            generator = self.engine.generator(options.seed)
            totals = _ReportTotals()
            frame = prepared.frame
            rows = len(frame)
            step = max(1, self.chunk_rows // completions)
            outputs: list[pd.DataFrame] = []
            uncertainties: list[pd.DataFrame] = []
            for start in range(0, rows, step):
                stop = min(rows, start + step)
                chunk = frame.iloc[start:stop]
                targets = None if prepared.targets is None else prepared.targets.iloc[start:stop]
                self._progress(job, start, rows, f"Imputing rows {start + 1:,}-{stop:,}")
                common = dict(
                    targets=targets,
                    flow_steps=options.flow_steps,
                    refinement_rounds=options.refinement_rounds,
                    max_rejection_attempts=options.max_rejection_attempts,
                    generator=generator,
                )
                if completions == 1:
                    output, report = self.engine.impute(loaded, chunk, **common)
                else:
                    output, uncertainty, report = self.engine.complete_rows(
                        loaded, chunk, completions_per_row=completions, **common
                    )
                    uncertainties.append(uncertainty)
                totals.add(report)
                outputs.append(output)

            imputed = pd.concat(outputs)
            mask = prepared.target_mask
            passthrough = prepared.passthrough
            if completions == 1:
                imputed = imputed.reset_index(drop=True)
                result = pd.concat([imputed, passthrough], axis=1)
                result = result.loc[:, prepared.column_order]
            else:
                imputed = imputed.reset_index()  # -> source_row, completion columns
                source = imputed["source_row"].to_numpy(dtype=int)
                extra = passthrough.iloc[source].reset_index(drop=True)
                body = pd.concat([imputed.drop(columns=["source_row", "completion"]), extra], axis=1)
                body = body.loc[:, prepared.column_order]
                # An upload may already carry these names (e.g. a re-uploaded result);
                # prefix ours rather than fail after all the imputation work is done.
                row_name, completion_name = "source_row", "completion"
                while row_name in body.columns or completion_name in body.columns:
                    row_name, completion_name = "_" + row_name, "_" + completion_name
                body.insert(0, completion_name, imputed["completion"].to_numpy())
                body.insert(0, row_name, source)
                result = body
                mask = np.repeat(mask, completions, axis=0)
            job.message = "Computing summary"
            job.constraint_report = totals.as_dict()
            summary = summarize(result, preprocessor, reference, target_mask=mask)
            summary["input"] = {key: prepared.report[key] for key in ("rows", "target_cells", "rows_with_targets", "omitted")}
            job.summary = summary
            uncertainty = pd.concat(uncertainties, ignore_index=True) if uncertainties else None
            self._store(job, result, uncertainty=uncertainty, mask=mask, schema=preprocessor.schema)

        return work
