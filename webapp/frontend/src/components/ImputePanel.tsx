import { useEffect, useState } from "react";
import { api } from "../api";
import type { ImputeOptions, InspectReport, Job, ModelDetail, RunOptions } from "../types";
import { formatCell, formatCount } from "../utils/format";
import { Figure } from "./Figure";
import { RunOptionsFields, optionsError } from "./RunOptionsFields";

export interface ImputeState {
  file: File | null;
  naText: string;
  mode: "single" | "multiple";
  completions: number;
  observedNull: string[];
  invalidPolicy: "error" | "impute";
  extraColumns: "keep" | "drop";
  options: RunOptions;
}

export function initialImputeState(model: ModelDetail): ImputeState {
  return {
    file: null,
    naText: "",
    mode: "single",
    completions: 10,
    observedNull: [],
    invalidPolicy: "error",
    extraColumns: "keep",
    options: { seed: model.defaults.seed, max_rejection_attempts: model.defaults.max_rejection_attempts, ...model.defaults.impute },
  };
}

interface Props {
  model: ModelDetail;
  state: ImputeState;
  setState: (updater: (state: ImputeState) => ImputeState) => void;
  onJob: (job: Job) => void;
}

function toOptions(state: ImputeState): ImputeOptions {
  return {
    na_values: state.naText.split(",").map((s) => s.trim()).filter(Boolean),
    observed_null_columns: state.observedNull,
    invalid_policy: state.invalidPolicy,
    extra_columns: state.extraColumns,
    completions_per_row: state.mode === "single" ? 1 : state.completions,
  };
}

export function ImputePanel({ model, state, setState, onJob }: Props) {
  const [report, setReport] = useState<InspectReport | null>(null);
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const defaults: RunOptions = {
    seed: model.defaults.seed,
    max_rejection_attempts: model.defaults.max_rejection_attempts,
    ...model.defaults.impute,
  };

  // Re-check the file whenever anything that changes how it is read or interpreted changes.
  useEffect(() => {
    if (!state.file) {
      setReport(null);
      setChecking(false);
      return;
    }
    let cancelled = false;
    const controller = new AbortController();
    setChecking(true);
    setError(null);
    const timer = window.setTimeout(() => {
      api
        .inspect(model.id, state.file!, toOptions(state), controller.signal)
        .then((r) => !cancelled && setReport(r))
        .catch((e: Error) => {
          if (!cancelled) {
            setReport(null);
            setError(e.message);
          }
        })
        .finally(() => !cancelled && setChecking(false));
    }, 250);
    return () => {
      cancelled = true;
      controller.abort(); // drop a superseded upload instead of letting it finish
      window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model.id, state.file, state.naText, state.invalidPolicy, state.extraColumns, state.observedNull.join("\u0000")]);

  const optionProblem = optionsError(state.options);
  const completionsProblem =
    state.mode === "multiple" && (!Number.isInteger(state.completions) || state.completions < 2 || state.completions > 1000)
      ? "Completions per row must be a whole number from 2 to 1000"
      : null;
  const outputRows = report ? report.rows * (state.mode === "single" ? 1 : state.completions) : 0;
  const tooMany = outputRows > model.limits.max_rows;

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      onJob(await api.impute(model.id, state.file!, { ...toOptions(state), ...state.options }));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const semantics = new Map(model.columns.map((c) => [c.name, c.missing_semantics]));

  return (
    <section className="panel" aria-label="Impute a CSV">
      <p className="lede">
        Upload rows with gaps. Blank cells (and any tokens you list) are filled by the model conditioned on everything observed
        in the row; observed cells are never changed. Columns the file leaves out are generated for every row.
      </p>
      <label className="dropzone">
        <input
          type="file"
          accept=".csv,text/csv"
          onChange={(e) => setState((s) => ({ ...s, file: e.target.files?.[0] ?? null, observedNull: [] }))}
        />
        <span>{state.file ? state.file.name : "Choose an incomplete CSV"}</span>
      </label>

      <div className="impute-grid">
        <fieldset className="choice">
          <legend>What to produce</legend>
          <label>
            <input type="radio" checked={state.mode === "single"} onChange={() => setState((s) => ({ ...s, mode: "single" }))} />
            <span>
              <strong>Fill every gap once</strong>
              <span className="small muted"> One completed table with the same rows as the upload.</span>
            </span>
          </label>
          <label>
            <input type="radio" checked={state.mode === "multiple"} onChange={() => setState((s) => ({ ...s, mode: "multiple" }))} />
            <span>
              <strong>Draw several completions per row</strong>
              <span className="small muted"> Alternative fills that show how uncertain each gap is, plus a per-cell uncertainty table.</span>
            </span>
          </label>
          {state.mode === "multiple" && (
            <label className="inline-field">
              <input
                type="number"
                min={2}
                max={1000}
                value={Number.isFinite(state.completions) ? state.completions : ""}
                onChange={(e) => setState((s) => ({ ...s, completions: e.target.value === "" ? NaN : Number(e.target.value) }))}
              />
              <span className="muted">completions per row</span>
            </label>
          )}
        </fieldset>

        <fieldset className="choice">
          <legend>Reading the file</legend>
          <label className="field">
            <span className="field-label">Extra null tokens</span>
            <input value={state.naText} placeholder="for example ?, NA" onChange={(e) => setState((s) => ({ ...s, naText: e.target.value }))} />
            <span className="field-help small">Comma-separated. Blank cells, and each column's declared missing-value tokens, are always null.</span>
          </label>
          <label>
            <input
              type="checkbox"
              checked={state.invalidPolicy === "impute"}
              onChange={(e) => setState((s) => ({ ...s, invalidPolicy: e.target.checked ? "impute" : "error" }))}
            />
            <span>Treat invalid cells as gaps and fill them</span>
          </label>
          <label>
            <input
              type="checkbox"
              checked={state.extraColumns === "keep"}
              onChange={(e) => setState((s) => ({ ...s, extraColumns: e.target.checked ? "keep" : "drop" }))}
            />
            <span>Keep columns the model does not know (IDs, notes) unchanged in the output</span>
          </label>
        </fieldset>
      </div>

      {report && report.nullable_columns.length > 0 && (
        <fieldset className="choice observed">
          <legend>Blanks that are real answers</legend>
          <p className="small muted">
            In these nullable columns a blank can mean the value genuinely does not exist. Tick a column to keep its blanks as
            they are and let the model condition on them instead of filling them.
          </p>
          <div className="observed-list">
            {report.nullable_columns.map((name) => (
              <label key={name}>
                <input
                  type="checkbox"
                  checked={state.observedNull.includes(name)}
                  onChange={(e) =>
                    setState((s) => ({
                      ...s,
                      observedNull: e.target.checked ? [...s.observedNull, name] : s.observedNull.filter((n) => n !== name),
                    }))
                  }
                />
                <span>
                  {name} <span className="muted small">({semantics.get(name)?.replace(/_/g, " ")})</span>
                </span>
              </label>
            ))}
          </div>
        </fieldset>
      )}

      {checking && <p className="muted small">Checking the file against the schema…</p>}
      {report && <InspectView report={report} />}

      <RunOptionsFields
        options={state.options}
        defaults={defaults}
        onChange={(options) => setState((s) => ({ ...s, options }))}
        note="Refinement defaults to 0 here, as in tabjepa-impute."
      />
      {(optionProblem || completionsProblem || tooMany) && (
        <ul className="problems small">
          {optionProblem && <li>{optionProblem}</li>}
          {completionsProblem && <li>{completionsProblem}</li>}
          {tooMany && <li>The output would have {outputRows.toLocaleString()} rows; the limit is {model.limits.max_rows.toLocaleString()}.</li>}
        </ul>
      )}
      {error && <p className="error-banner" role="alert">{error}</p>}
      <div className="actions">
        <button
          type="button"
          className="primary"
          disabled={busy || checking || !report?.can_run || Boolean(optionProblem || completionsProblem || tooMany)}
          onClick={run}
        >
          {busy
            ? "Submitting…"
            : report
              ? `Fill ${formatCount(report.target_cells)} cells${state.mode === "multiple" ? ` × ${state.completions}` : ""}`
              : "Fill gaps"}
        </button>
      </div>
    </section>
  );
}

function InspectView({ report }: { report: InspectReport }) {
  return (
    <div className="inspect">
      <div className="inspect-figures">
        <Figure value={formatCount(report.rows)} label="rows" />
        <Figure value={formatCount(report.target_cells)} label="cells to fill" />
        <Figure value={formatCount(report.rows_with_targets)} label="rows with gaps" />
        <Figure value={String(report.omitted.length)} label="columns to generate" />
      </div>
      {report.errors.length > 0 && (
        <div className="error-banner" role="alert">
          <strong>Fix these before running</strong>
          <ul>
            {report.errors.map((e) => (
              <li key={e}>{e}</li>
            ))}
          </ul>
        </div>
      )}
      {report.warnings.length > 0 && (
        <ul className="warnings small">
          {report.warnings.map((w) => (
            <li key={w}>{w}</li>
          ))}
        </ul>
      )}
      <div className="table-scroll">
        <table className="mini-table">
          <thead>
            <tr>
              <th>Column</th>
              <th className="num-cell">Blanks</th>
              <th className="num-cell">To fill</th>
              <th className="num-cell">Invalid</th>
              <th>Notes</th>
            </tr>
          </thead>
          <tbody>
            {report.columns.map((c) => (
              <tr key={c.name} className={c.invalid ? "is-invalid" : undefined}>
                <td>{c.name}</td>
                <td className="num-cell">{formatCount(c.nulls)}</td>
                <td className="num-cell">{formatCount(c.targets ?? 0)}</td>
                <td className="num-cell">{c.invalid ? formatCount(c.invalid) : ""}</td>
                <td className="small">
                  {[
                    c.invalid_examples.length ? `e.g. ${c.invalid_examples.slice(0, 3).join(", ")}` : "",
                    c.rounded ? `${c.rounded} rounded` : "",
                    c.clamped ? `${c.clamped} outside training range` : "",
                  ]
                    .filter(Boolean)
                    .join("; ")}
                </td>
              </tr>
            ))}
            {report.omitted.map((name) => (
              <tr key={name} className="is-omitted">
                <td>{name}</td>
                <td className="num-cell">–</td>
                <td className="num-cell">{formatCount(report.rows)}</td>
                <td />
                <td className="small">not in the file, generated for every row</td>
              </tr>
            ))}
            {report.extra.map((c) => (
              <tr key={c.name} className="is-extra">
                <td>{c.name}</td>
                <td className="num-cell">{formatCount(c.nulls)}</td>
                <td className="num-cell">–</td>
                <td />
                <td className="small">not in the schema</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <details>
        <summary className="small">First {report.preview.rows.length} rows as read</summary>
        <div className="table-scroll">
          <table className="mini-table">
            <thead>
              <tr>
                {report.preview.columns.map((c) => (
                  <th key={c}>{c}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {report.preview.rows.map((row, i) => (
                <tr key={i}>
                  {row.map((cell, j) => (
                    <td key={j} className={cell === null ? "null-cell" : undefined}>
                      {cell === null ? "∅" : formatCell(cell)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}
