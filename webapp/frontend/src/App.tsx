import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { GeneratePanel, initialGenerateState, type GenerateState } from "./components/GeneratePanel";
import { History } from "./components/History";
import { ImputePanel, initialImputeState, type ImputeState } from "./components/ImputePanel";
import { JobView } from "./components/JobView";
import { SchemaRail } from "./components/SchemaRail";
import type { Column, Health, Job, ModelDetail, ModelSummary } from "./types";
import { newCondition } from "./utils/conditions";
import { formatBytes, uid } from "./utils/format";

type Tab = "generate" | "impute" | "runs";

function readHash(): { model?: string; job?: string } {
  const params = new URLSearchParams(window.location.hash.slice(1));
  return { model: params.get("model") ?? undefined, job: params.get("job") ?? undefined };
}

function writeHash(model: string | null, job: string | null) {
  const params = new URLSearchParams();
  if (model) params.set("model", model);
  if (job) params.set("job", job);
  const next = params.toString();
  if (window.location.hash.slice(1) !== next) window.history.replaceState(null, "", next ? `#${next}` : " ");
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [models, setModels] = useState<ModelSummary[] | null>(null);
  const [modelId, setModelId] = useState<string | null>(readHash().model ?? null);
  const [model, setModel] = useState<ModelDetail | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("generate");
  const [generate, setGenerate] = useState<GenerateState | null>(null);
  const [impute, setImpute] = useState<ImputeState | null>(null);
  const [jobId, setJobId] = useState<string | null>(readHash().job ?? null);
  const [historyKey, setHistoryKey] = useState(0);

  const refreshModels = useCallback(() => {
    setLoadError(null);
    api
      .models()
      .then((list) => {
        setModels(list);
        const usable = list.filter((m) => !m.error && m.supported !== false);
        setModelId((current) => (current && list.some((m) => m.id === current) ? current : usable[0]?.id ?? null));
      })
      .catch((e: Error) => setLoadError(e.message));
  }, []);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
    refreshModels();
  }, [refreshModels]);

  useEffect(() => {
    if (!modelId) return;
    let cancelled = false;
    setModel(null);
    setLoadError(null);
    api
      .model(modelId)
      .then((detail) => {
        if (cancelled) return;
        setModel(detail);
        setGenerate(initialGenerateState(detail));
        setImpute(initialImputeState(detail));
      })
      .catch((e: Error) => !cancelled && setLoadError(e.message));
    return () => {
      cancelled = true;
    };
  }, [modelId]);

  useEffect(() => writeHash(modelId, jobId), [modelId, jobId]);

  const selectModel = (id: string) => {
    setModelId(id);
    setJobId(null);
  };

  const openJob = (job: Job) => {
    if (job.model_id !== modelId) setModelId(job.model_id);
    setJobId(job.id);
    setHistoryKey((k) => k + 1);
  };

  const pickColumn = (column: Column) => {
    setGenerate((state) => {
      if (!state || state.mode !== "build") return state;
      return {
        ...state,
        scenarios: state.scenarios.map((s) =>
          s.key !== state.active || s.conditions.some((c) => c.column === column.name)
            ? s
            : { ...s, conditions: [...s.conditions, newCondition(column, uid("c"))] },
        ),
      };
    });
  };

  const activeConditions =
    tab === "generate" && generate?.mode === "build"
      ? generate.scenarios.find((s) => s.key === generate.active)?.conditions ?? []
      : null;
  const selected = models?.find((m) => m.id === modelId);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden />
          <span>TabJEPA Studio</span>
        </div>
        <div className="model-select">
          <label htmlFor="model">Model</label>
          <select id="model" value={modelId ?? ""} onChange={(e) => selectModel(e.target.value)} disabled={!models?.length}>
            {!models?.length && <option value="">No checkpoints found</option>}
            {models?.map((m) => (
              <option key={m.id} value={m.id} disabled={Boolean(m.error) || m.supported === false}>
                {m.dataset ?? "unreadable"} ({m.label})
              </option>
            ))}
          </select>
          <button type="button" className="link" onClick={refreshModels}>
            Rescan
          </button>
        </div>
        <div className="device small" title={health?.device.error ?? health?.model_dirs.join("\n")}>
          {health ? (health.device.error ? "torch unavailable" : `device ${health.device.resolved}`) : "backend offline"}
        </div>
      </header>

      {loadError && <p className="error-banner page-error">{loadError}</p>}
      {models && models.length === 0 && (
        <div className="empty page-empty">
          <h2>No checkpoints found</h2>
          <p>
            The backend scans {health?.model_dirs.join(", ") ?? "the configured model directories"} for <code>.pt</code> files.
            Train a model with <code>tabjepa-train</code>, or point <code>TABJEPA_MODEL_DIRS</code> at the folders that hold your
            checkpoints, then rescan.
          </p>
        </div>
      )}

      {model && generate && impute && (
        <div className="workspace">
          <SchemaRail model={model} conditions={activeConditions} onPick={activeConditions ? pickColumn : null} />
          <main className="main">
            <div className="model-head">
              <h1>{model.dataset}</h1>
              <p className="muted small">
                {model.columns.length} columns, {model.constraints.length} declared constraint{model.constraints.length === 1 ? "" : "s"},
                {" "}checkpoint {selected ? formatBytes(selected.size_bytes) : ""} at {model.label}
              </p>
            </div>
            <nav className="tabs" role="tablist" aria-label="Task">
              {(
                [
                  ["generate", "Generate"],
                  ["impute", "Impute a CSV"],
                  ["runs", "Runs"],
                ] as [Tab, string][]
              ).map(([key, label]) => (
                <button key={key} role="tab" aria-selected={tab === key} className="tab" onClick={() => setTab(key)}>
                  {label}
                </button>
              ))}
            </nav>
            {tab === "generate" && (
              <GeneratePanel
                model={model}
                state={generate}
                setState={(fn) => setGenerate((s) => (s ? fn(s) : s))}
                onJob={openJob}
              />
            )}
            {tab === "impute" && (
              <ImputePanel model={model} state={impute} setState={(fn) => setImpute((s) => (s ? fn(s) : s))} onJob={openJob} />
            )}
            {tab === "runs" && <History modelId={model.id} refreshKey={historyKey} onOpen={openJob} />}
            {jobId && (
              <JobView
                jobId={jobId}
                onClose={() => setJobId(null)}
                onChange={(job) => {
                  if (job.status !== "queued" && job.status !== "running") setHistoryKey((k) => k + 1);
                }}
              />
            )}
          </main>
        </div>
      )}
      {modelId && !model && !loadError && <p className="muted page-empty">Reading the checkpoint schema…</p>}
    </div>
  );
}
