import { useState } from "react";
import type { ColumnSummary, Job } from "../types";
import { formatCount, formatDuration, formatNumber, formatPercent } from "../utils/format";
import { Distribution, numericBars } from "./Distribution";
import { Figure } from "./Figure";

function similarityClass(value: number | null): string {
  if (value === null) return "sim";
  if (value >= 0.9) return "sim sim-high";
  if (value >= 0.75) return "sim sim-mid";
  return "sim sim-low";
}

function ColumnTile({ column }: { column: ColumnSummary }) {
  const numeric = column.family === "numeric";
  const bars = numeric
    ? numericBars(column.histogram?.edges ?? [], column.histogram?.shares ?? null, column.reference?.shares ?? null)
    : (column.categories ?? []).map((c) => ({ label: c.value, value: c.share, reference: c.reference_share }));
  return (
    <article className="tile">
      <header className="tile-head">
        <h4 title={column.name}>{column.name}</h4>
        <span className={similarityClass(column.similarity)} title={numeric ? "1 − KS distance to the reference" : "1 − total variation distance to the reference"}>
          {column.similarity === null ? "–" : column.similarity.toFixed(2)}
        </span>
      </header>
      <p className="tile-tags small">
        <span>{column.kind}</span>
        {column.conditioned && <span className="tag tag-cond">conditioned</span>}
        {column.imputed ? <span className="tag tag-imp">{formatCount(column.imputed)} filled</span> : null}
      </p>
      <Distribution bars={bars} height={64} title={`${column.name}: output against reference`} />
      {numeric ? (
        <dl className="tile-stats small">
          <div>
            <dt>mean</dt>
            <dd>
              {formatNumber(column.mean ?? null)} <span className="muted">/ {formatNumber(column.reference?.mean ?? null)}</span>
            </dd>
          </div>
          <div>
            <dt>median</dt>
            <dd>
              {formatNumber(column.quantiles?.p50 ?? null)} <span className="muted">/ {formatNumber(column.reference?.quantiles?.p50 ?? null)}</span>
            </dd>
          </div>
          <div>
            <dt>std ratio</dt>
            <dd>{column.std_ratio == null ? "–" : `${column.std_ratio.toFixed(2)}×`}</dd>
          </div>
          <div>
            <dt>range</dt>
            <dd>
              {formatNumber(column.quantiles?.min ?? null)} – {formatNumber(column.quantiles?.max ?? null)}
            </dd>
          </div>
        </dl>
      ) : (
        <dl className="tile-stats small">
          <div>
            <dt>most common</dt>
            <dd>
              {column.categories?.slice().sort((a, b) => b.share - a.share)[0]?.value ?? "–"}{" "}
              <span className="muted">{formatPercent(column.categories?.slice().sort((a, b) => b.share - a.share)[0]?.share ?? null)}</span>
            </dd>
          </div>
          <div>
            <dt>distinct</dt>
            <dd>{formatCount(column.distinct)}</dd>
          </div>
          {column.other && column.other.categories > 0 && (
            <div>
              <dt>{column.other.categories} more</dt>
              <dd>
                {formatPercent(column.other.share)} <span className="muted">/ {formatPercent(column.other.reference_share)}</span>
              </dd>
            </div>
          )}
        </dl>
      )}
      <p className="tile-foot small muted">
        {column.missing ? `${formatPercent(column.missing_rate)} missing` : "no missing values"}
      </p>
    </article>
  );
}

export function SummaryCard({ job }: { job: Job }) {
  const summary = job.summary!;
  const [view, setView] = useState<"all" | "filled">("all");
  const imputation = job.kind === "impute";
  const columns = view === "filled" && summary.imputed_columns ? summary.imputed_columns : summary.columns;
  const o = summary.overview;
  const report = job.constraint_report;
  const repairs = Object.entries(report?.repairs ?? {});
  const options = job.params.options ?? {};

  return (
    <section className="summary card" aria-label="Summary">
      <header className="summary-head">
        <div>
          <h3>Summary</h3>
          <p className="small muted">
            Solid bars are the output, pale bars the reference ({o.reference.source === "holdout" ? `${formatCount(o.reference.rows)} held-out rows` : "training quantile grid, approximate for numbers"}).
            The score on each column is its marginal similarity to the reference, from 0 to 1.
          </p>
        </div>
      </header>

      <div className="figures">
        <Figure value={formatCount(o.rows)} label={job.kind === "impute" && job.params.completions_per_row > 1 ? `rows (${job.params.completions_per_row} per input row)` : "rows"} />
        <Figure value={String(o.columns)} label="columns" />
        {imputation ? (
          <>
            <Figure value={formatCount(o.imputed_cells ?? 0)} label="cells filled" />
            <Figure value={formatCount(o.rows_with_imputations ?? 0)} label="rows touched" />
            <Figure value={formatCount(o.imputed_as_missing ?? 0)} label="left blank by the model" />
          </>
        ) : (
          <Figure value={formatCount(o.missing_cells)} label="missing cells" />
        )}
        <Figure value={formatCount(o.duplicate_rows)} label="duplicate rows" />
        <Figure
          value={o.mean_similarity === null ? "–" : o.mean_similarity.toFixed(3)}
          label="mean similarity, unconditioned columns"
        />
        <Figure value={formatDuration(job.elapsed)} label="run time" />
      </div>

      <div className="summary-meta small">
        <div>
          <h5>Sampler</h5>
          <p>
            seed {options.seed}, {options.flow_steps} flow steps, {options.refinement_rounds} refinement rounds
            {job.params.strategy ? `, ${job.params.strategy === "filter" ? "filter" : "per-row assignment"} for sets` : ""}
          </p>
        </div>
        <div>
          <h5>Constraints</h5>
          {repairs.length === 0 ? (
            <p>No repairs were needed{report ? `; ${formatCount(report.model_calls)} model calls` : ""}.</p>
          ) : (
            <p>
              {repairs.map(([name, count]) => `${name}: ${formatCount(count)} repaired`).join("; ")}
              {report && report.max_rejection_attempts_used > 0 ? `; up to ${report.max_rejection_attempts_used} resampling rounds` : ""}
            </p>
          )}
        </div>
        {Array.isArray(job.params.scenarios) && (
          <div>
            <h5>Conditions</h5>
            <ul className="plain">
              {job.params.scenarios.map((s: { name: string; rows: number; conditions: string[] }, index: number) => (
                <li key={index}>
                  {job.params.scenarios.length > 1 && <strong>{s.name}: </strong>}
                  {s.conditions.length ? s.conditions.join(", ") : "unconditional"} ({formatCount(s.rows)} rows)
                </li>
              ))}
            </ul>
          </div>
        )}
        {job.kind === "generate_csv" && (
          <div>
            <h5>Conditions</h5>
            <p>
              {job.params.file}: {(job.params.conditioned_columns ?? []).join(", ")} fixed per row
            </p>
          </div>
        )}
      </div>

      {summary.imputed_columns && (
        <div className="segmented small" role="tablist" aria-label="Which cells to summarise">
          <button role="tab" aria-selected={view === "all"} onClick={() => setView("all")}>
            All cells
          </button>
          <button role="tab" aria-selected={view === "filled"} onClick={() => setView("filled")}>
            Filled cells only
          </button>
        </div>
      )}
      <div className="tiles">
        {columns.map((column) => (
          <ColumnTile key={column.name} column={column} />
        ))}
      </div>
    </section>
  );
}
