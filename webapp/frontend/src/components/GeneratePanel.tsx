import { useState } from "react";
import { api } from "../api";
import type { Job, ModelDetail, RunOptions, ScenarioDraft } from "../types";
import { newCondition, scenarioErrors } from "../utils/conditions";
import { uid } from "../utils/format";
import { ConditionEditor } from "./ConditionEditor";
import { RunOptionsFields, optionsError } from "./RunOptionsFields";

export interface GenerateState {
  mode: "build" | "csv";
  scenarios: ScenarioDraft[];
  active: string; // key of the scenario the schema rail adds to
  strategy: "marginal" | "filter";
  addScenarioColumn: boolean;
  options: RunOptions;
}

export function initialGenerateState(model: ModelDetail): GenerateState {
  const key = uid("s");
  return {
    mode: "build",
    scenarios: [{ key, name: "Scenario 1", rows: 1000, conditions: [] }],
    active: key,
    strategy: "marginal",
    addScenarioColumn: true,
    options: { seed: model.defaults.seed, max_rejection_attempts: model.defaults.max_rejection_attempts, ...model.defaults.generate },
  };
}

interface Props {
  model: ModelDetail;
  state: GenerateState;
  setState: (updater: (state: GenerateState) => GenerateState) => void;
  onJob: (job: Job) => void;
}

export function GeneratePanel({ model, state, setState, onJob }: Props) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [naValues, setNaValues] = useState("");
  const defaults: RunOptions = {
    seed: model.defaults.seed,
    max_rejection_attempts: model.defaults.max_rejection_attempts,
    ...model.defaults.generate,
  };

  const updateScenario = (key: string, fn: (s: ScenarioDraft) => ScenarioDraft) =>
    setState((st) => ({ ...st, scenarios: st.scenarios.map((s) => (s.key === key ? fn(s) : s)) }));

  const addScenario = (copyFrom?: ScenarioDraft) =>
    setState((st) => {
      const key = uid("s");
      const base: ScenarioDraft = copyFrom
        ? { ...copyFrom, key, name: `${copyFrom.name} copy`, conditions: copyFrom.conditions.map((c) => ({ ...c, key: uid("c") })) }
        : { key, name: `Scenario ${st.scenarios.length + 1}`, rows: 1000, conditions: [] };
      return { ...st, scenarios: [...st.scenarios, base], active: key };
    });

  // Guarded: a click on "Remove" bubbles to the scenario and must not re-activate it.
  const activate = (key: string) =>
    setState((st) => (st.scenarios.some((s) => s.key === key) ? { ...st, active: key } : st));

  const removeScenario = (key: string) =>
    setState((st) => {
      const scenarios = st.scenarios.filter((s) => s.key !== key);
      return { ...st, scenarios, active: st.active === key ? scenarios[0]?.key ?? "" : st.active };
    });

  const totalRows = state.scenarios.reduce((n, s) => n + (Number.isFinite(s.rows) ? s.rows : 0), 0);
  const problems = state.scenarios.flatMap((s) =>
    scenarioErrors(model, s).map((e) => (state.scenarios.length > 1 ? `${s.name}: ${e}` : e)),
  );
  if (totalRows > model.limits.max_rows) problems.push(`At most ${model.limits.max_rows.toLocaleString()} rows per run`);
  const optionProblem = optionsError(state.options);
  if (optionProblem) problems.push(optionProblem);
  const hasSetConditions = state.scenarios.some((s) => s.conditions.some((c) => c.op === "in" || c.op === "between"));
  const conditionCount = state.scenarios.reduce((n, s) => n + s.conditions.length, 0);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const job =
        state.mode === "build"
          ? await api.generate(model.id, {
              scenarios: state.scenarios,
              strategy: state.strategy,
              add_scenario_column: state.scenarios.length > 1 && state.addScenarioColumn,
              options: state.options,
            })
          : await api.generateFromCsv(model.id, file!, {
              ...state.options,
              na_values: naValues.split(",").map((s) => s.trim()).filter(Boolean),
            });
      onJob(job);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const unused = (scenario: ScenarioDraft) =>
    model.columns.filter((c) => !scenario.conditions.some((d) => d.column === c.name));

  return (
    <section className="panel" aria-label="Generate rows">
      <div className="segmented" role="tablist" aria-label="How to specify conditions">
        <button role="tab" aria-selected={state.mode === "build"} onClick={() => setState((s) => ({ ...s, mode: "build" }))}>
          Build conditions
        </button>
        <button role="tab" aria-selected={state.mode === "csv"} onClick={() => setState((s) => ({ ...s, mode: "csv" }))}>
          Row-by-row CSV
        </button>
      </div>

      {state.mode === "build" ? (
        <>
          <p className="lede">
            Leave a scenario without conditions to sample the model freely, or pick columns from the schema to fix their values.
            Several scenarios produce one table, for example 500 rows per class.
          </p>
          <div className="scenarios">
            {state.scenarios.map((scenario) => {
              const active = scenario.key === state.active;
              const remaining = unused(scenario);
              return (
                <div
                  key={scenario.key}
                  className={active ? "scenario is-active" : "scenario"}
                  onFocusCapture={() => !active && activate(scenario.key)}
                  onClick={() => !active && activate(scenario.key)}
                >
                  <div className="scenario-head">
                    <input
                      className="scenario-name"
                      aria-label="Scenario name"
                      value={scenario.name}
                      onChange={(e) => updateScenario(scenario.key, (s) => ({ ...s, name: e.target.value }))}
                    />
                    <label className="rows-field">
                      <input
                        type="number"
                        min={1}
                        max={model.limits.max_rows}
                        step={1}
                        aria-label="Rows"
                        value={Number.isFinite(scenario.rows) ? scenario.rows : ""}
                        onChange={(e) =>
                          updateScenario(scenario.key, (s) => ({ ...s, rows: e.target.value === "" ? NaN : Number(e.target.value) }))
                        }
                      />
                      <span className="muted">rows</span>
                    </label>
                    <span className="scenario-actions">
                      <button
                        type="button"
                        className="link"
                        onClick={(e) => {
                          e.stopPropagation(); // keep the new copy active
                          addScenario(scenario);
                        }}
                      >
                        Duplicate
                      </button>
                      {state.scenarios.length > 1 && (
                        <button
                          type="button"
                          className="link danger"
                          onClick={(e) => {
                            e.stopPropagation();
                            removeScenario(scenario.key);
                          }}
                        >
                          Remove
                        </button>
                      )}
                    </span>
                  </div>
                  {scenario.conditions.length === 0 ? (
                    <p className="empty-conditions small muted">
                      No conditions: every column is sampled from the model{active ? ". Select a column in the schema to fix it." : "."}
                    </p>
                  ) : (
                    <div className="conditions">
                      {scenario.conditions.map((condition) => (
                        <ConditionEditor
                          key={condition.key}
                          model={model}
                          scenario={scenario}
                          condition={condition}
                          onChange={(next) =>
                            updateScenario(scenario.key, (s) => ({
                              ...s,
                              conditions: s.conditions.map((c) => (c.key === condition.key ? next : c)),
                            }))
                          }
                          onRemove={() =>
                            updateScenario(scenario.key, (s) => ({
                              ...s,
                              conditions: s.conditions.filter((c) => c.key !== condition.key),
                            }))
                          }
                        />
                      ))}
                    </div>
                  )}
                  {remaining.length > 0 && (
                    <select
                      className="add-condition"
                      aria-label="Add a condition"
                      value=""
                      onChange={(e) => {
                        const column = model.columns.find((c) => c.name === e.target.value);
                        if (column)
                          updateScenario(scenario.key, (s) => ({
                            ...s,
                            conditions: [...s.conditions, newCondition(column, uid("c"))],
                          }));
                      }}
                    >
                      <option value="">Add a condition…</option>
                      {remaining.map((c) => (
                        <option key={c.name} value={c.name}>
                          {c.name}
                        </option>
                      ))}
                    </select>
                  )}
                </div>
              );
            })}
            <button type="button" className="secondary" onClick={() => addScenario()}>
              Add scenario
            </button>
          </div>

          {hasSetConditions && (
            <fieldset className="strategy">
              <legend>For “is one of” and “is between”</legend>
              <label>
                <input
                  type="radio"
                  name="strategy"
                  checked={state.strategy === "marginal"}
                  onChange={() => setState((s) => ({ ...s, strategy: "marginal" }))}
                />
                <span>
                  <strong>Assign a value to each row</strong>
                  <span className="small muted">
                    {" "}Draws a concrete value per row from the reference distribution inside your set, then conditions on it.
                    Fast and always returns every row, but the drawn values ignore your other conditions.
                  </span>
                </span>
              </label>
              <label>
                <input
                  type="radio"
                  name="strategy"
                  checked={state.strategy === "filter"}
                  onChange={() => setState((s) => ({ ...s, strategy: "filter" }))}
                />
                <span>
                  <strong>Keep matching model samples</strong>
                  <span className="small muted">
                    {" "}Samples with the exact conditions only and keeps rows that fall inside your sets. Follows the model's own
                    joint distribution, but narrow sets take many draws and may return fewer rows.
                  </span>
                </span>
              </label>
            </fieldset>
          )}
          {state.scenarios.length > 1 && (
            <label className="check-line">
              <input
                type="checkbox"
                checked={state.addScenarioColumn}
                onChange={(e) => setState((s) => ({ ...s, addScenarioColumn: e.target.checked }))}
              />
              Add a column with each row's scenario name
            </label>
          )}
        </>
      ) : (
        <div className="csv-mode">
          <p className="lede">
            Upload a CSV with one row per output row. Its columns are fixed exactly as given, a blank cell means “missing”
            (nullable columns only), and every schema column the file leaves out is generated.
          </p>
          <label className="dropzone">
            <input type="file" accept=".csv,text/csv" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
            <span>{file ? file.name : "Choose a conditions CSV"}</span>
          </label>
          <label className="field">
            <span className="field-label">Extra null tokens</span>
            <input value={naValues} placeholder="for example ?, NA, unknown" onChange={(e) => setNaValues(e.target.value)} />
            <span className="field-help small">Comma-separated. Blank cells are always null.</span>
          </label>
        </div>
      )}

      <RunOptionsFields
        options={state.options}
        defaults={defaults}
        onChange={(options) => setState((s) => ({ ...s, options }))}
      />

      {state.mode === "build" && problems.length > 0 && (
        <ul className="problems small" aria-live="polite">
          {problems.slice(0, 6).map((p) => (
            <li key={p}>{p}</li>
          ))}
        </ul>
      )}
      {error && <p className="error-banner" role="alert">{error}</p>}
      <div className="actions">
        <button
          type="button"
          className="primary"
          disabled={busy || (state.mode === "build" ? problems.length > 0 : !file || Boolean(optionProblem))}
          onClick={run}
        >
          {busy
            ? "Submitting…"
            : state.mode === "csv"
              ? "Generate from CSV"
              : `Generate ${totalRows.toLocaleString()} ${conditionCount ? "conditioned " : ""}rows`}
        </button>
      </div>
    </section>
  );
}
