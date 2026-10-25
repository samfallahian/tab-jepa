import { useEffect, useState } from "react";
import { api } from "../api";
import type { Job } from "../types";
import { formatCount, formatDuration, formatTime } from "../utils/format";

interface Props {
  modelId: string;
  refreshKey: number;
  onOpen: (job: Job) => void;
}

const STATUS_LABEL: Record<Job["status"], string> = {
  queued: "Queued",
  running: "Running",
  done: "Done",
  error: "Failed",
  cancelled: "Cancelled",
};

function describe(job: Job): string {
  if (job.kind === "impute") {
    const k = job.params.completions_per_row ?? 1;
    return `${job.params.file ?? "CSV"}: ${formatCount(job.params.target_cells)} cells${k > 1 ? `, ${k} completions per row` : ""}`;
  }
  if (job.kind === "generate_csv") return `${job.params.file ?? "CSV"}: ${formatCount(job.params.rows)} conditioned rows`;
  const scenarios = (job.params.scenarios ?? []) as { conditions: string[] }[];
  const conditioned = scenarios.some((s) => s.conditions.length);
  return `${formatCount(job.params.total_rows)} rows, ${conditioned ? `${scenarios.length} scenario${scenarios.length > 1 ? "s" : ""}` : "unconditional"}`;
}

/** Earlier runs for this model; results persist on the server between sessions. */
export function History({ modelId, refreshKey, onOpen }: Props) {
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    let cancelled = false;
    api
      .jobs(modelId)
      .then((j) => !cancelled && setJobs(j))
      .catch((e: Error) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, [modelId, refreshKey, tick]);

  if (error) return <p className="error-banner">{error}</p>;
  if (!jobs) return <p className="muted small">Loading runs…</p>;
  if (jobs.length === 0)
    return <p className="empty">No runs for this model yet. Generate rows or impute a file and they will be listed here.</p>;

  return (
    <section className="panel" aria-label="Previous runs">
      <table className="mini-table history">
        <thead>
          <tr>
            <th>Started</th>
            <th>Run</th>
            <th>Status</th>
            <th className="num-cell">Rows</th>
            <th className="num-cell">Time</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {jobs.map((job) => (
            <tr key={job.id}>
              <td>{formatTime(job.created)}</td>
              <td>{describe(job)}</td>
              <td>
                <span className={`status status-${job.status}`}>{STATUS_LABEL[job.status]}</span>
              </td>
              <td className="num-cell">{job.status === "done" ? formatCount(job.result_rows) : ""}</td>
              <td className="num-cell">{formatDuration(job.elapsed)}</td>
              <td className="row-actions">
                <button type="button" className="link" onClick={() => onOpen(job)}>
                  Open
                </button>
                {job.status === "done" && (
                  <a className="link" href={api.downloadUrl(job.id)} download>
                    CSV
                  </a>
                )}
                {job.status !== "running" && job.status !== "queued" && (
                  <button
                    type="button"
                    className="link danger"
                    onClick={() => api.remove(job.id).then(() => setTick((t) => t + 1)).catch((e: Error) => setError(e.message))}
                  >
                    Delete
                  </button>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
