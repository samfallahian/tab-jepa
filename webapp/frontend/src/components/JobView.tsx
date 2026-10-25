import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { Job } from "../types";
import { formatCount, formatDuration } from "../utils/format";
import { DataTable } from "./DataTable";
import { KIND_TAG } from "./SchemaRail";
import { SummaryCard } from "./SummaryCard";

const KIND_LABEL: Record<Job["kind"], string> = {
  generate: "Generated rows",
  generate_csv: "Generated from a conditions CSV",
  impute: "Imputed CSV",
};

interface Props {
  jobId: string;
  onChange?: (job: Job) => void;
  onClose: () => void;
}

/** Follows a job until it finishes, then shows its summary, rows and downloads. */
export function JobView({ jobId, onChange, onClose }: Props) {
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [table, setTable] = useState<"result" | "uncertainty">("result");
  const root = useRef<HTMLElement>(null);

  // Bring a newly opened run into view; it renders below the form that started it.
  useEffect(() => {
    root.current?.scrollIntoView({ block: "start" });
  }, [jobId]);

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    setJob(null);
    setTable("result");
    const poll = async () => {
      try {
        const next = await api.job(jobId);
        if (cancelled) return;
        setJob(next);
        setError(null);
        onChange?.(next);
        if (next.status === "queued" || next.status === "running") timer = window.setTimeout(poll, 700);
      } catch (e) {
        if (!cancelled) setError((e as Error).message);
      }
    };
    poll();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId]);

  if (error && !job) return <p className="error-banner">{error}</p>;
  if (!job)
    return (
      <section className="job" ref={root}>
        <p className="muted small">Loading…</p>
      </section>
    );

  const running = job.status === "queued" || job.status === "running";
  const kinds = Object.fromEntries(job.result_columns.map((c) => [c.name, c.kind ? KIND_TAG[c.kind] ?? c.kind : null]));

  return (
    <section className="job" aria-live="polite" ref={root}>
      <header className="job-head">
        <div>
          <h2>{KIND_LABEL[job.kind]}</h2>
          <p className="small muted">
            {job.dataset}, {job.model_label}
            {job.params.file ? `, from ${job.params.file}` : ""}
          </p>
        </div>
        <div className="job-actions">
          {running && (
            <button type="button" className="secondary" onClick={() => api.cancel(job.id).then(setJob).catch((e: Error) => setError(e.message))}>
              Cancel run
            </button>
          )}
          {job.status === "done" && (
            <>
              <a className="button primary" href={api.downloadUrl(job.id)} download>
                Download CSV
              </a>
              {job.has_uncertainty && (
                <a className="button secondary" href={api.downloadUrl(job.id, "uncertainty")} download>
                  Download uncertainty CSV
                </a>
              )}
            </>
          )}
          <button type="button" className="link" onClick={onClose}>
            Close
          </button>
        </div>
      </header>

      {error && <p className="error-banner">{error}</p>}
      {running && (
        <div className="progress-block">
          <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(job.progress * 100)}>
            <span style={{ width: `${Math.max(3, job.progress * 100)}%` }} />
          </div>
          <p className="small">
            {job.status === "queued" ? "Waiting for the previous run to finish" : job.message}
            {job.elapsed ? `, ${formatDuration(job.elapsed)} elapsed` : ""}
          </p>
        </div>
      )}
      {job.status === "error" && (
        <div className="error-banner" role="alert">
          <strong>The run failed.</strong> {job.error}
        </div>
      )}
      {job.status === "cancelled" && <p className="notice">This run was cancelled; nothing was saved.</p>}
      {job.warnings.length > 0 && (
        <ul className="warnings small">
          {job.warnings.map((w) => (
            <li key={w}>{w}</li>
          ))}
        </ul>
      )}

      {job.status === "done" && job.summary && (
        <>
          <SummaryCard job={job} />
          <section className="card rows-card" aria-label="Rows">
            <header className="rows-head">
              <h3>Rows</h3>
              {job.has_uncertainty && (
                <div className="segmented small" role="tablist" aria-label="Table">
                  <button role="tab" aria-selected={table === "result"} onClick={() => setTable("result")}>
                    Completions
                  </button>
                  <button role="tab" aria-selected={table === "uncertainty"} onClick={() => setTable("uncertainty")}>
                    Per-cell uncertainty
                  </button>
                </div>
              )}
              {job.has_mask && table === "result" && (
                <span className="legend small">
                  <span className="swatch imputed" aria-hidden /> filled by the model
                </span>
              )}
              <span className="small muted">{formatCount(job.result_rows)} rows</span>
            </header>
            <DataTable jobId={job.id} table={table} kinds={table === "result" ? kinds : undefined} />
          </section>
        </>
      )}
    </section>
  );
}
