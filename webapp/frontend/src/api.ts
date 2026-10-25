import type {
  Health,
  ImputeOptions,
  InspectReport,
  Job,
  ModelDetail,
  ModelSummary,
  Page,
  RunOptions,
  ScenarioDraft,
} from "./types";

const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(BASE + path, init);
  } catch (error) {
    if ((error as Error).name === "AbortError") throw error;
    throw new ApiError(0, "The backend is not reachable. Start it with `uvicorn tabjepa_studio.api:app` in webapp/backend.");
  }
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

function json(body: unknown): RequestInit {
  return { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

function form(file: File, options: unknown, signal?: AbortSignal): RequestInit {
  const data = new FormData();
  data.append("file", file);
  data.append("options", JSON.stringify(options));
  return { method: "POST", body: data, signal };
}

/** Strip client-only keys and empty fields before sending scenarios to the backend. */
export function serializeScenarios(scenarios: ScenarioDraft[]) {
  return scenarios.map((scenario) => ({
    name: scenario.name,
    rows: scenario.rows,
    conditions: scenario.conditions.map((c) => {
      switch (c.op) {
        case "equals":
          return { column: c.column, op: c.op, value: c.value };
        case "in":
          return { column: c.column, op: c.op, values: c.values ?? [], weights: c.weights ?? null };
        case "between":
          return { column: c.column, op: c.op, min: c.min, max: c.max };
        case "missing":
          return { column: c.column, op: c.op };
      }
    }),
  }));
}

export const api = {
  health: () => request<Health>("/api/health"),
  models: () => request<ModelSummary[]>("/api/models"),
  model: (id: string) => request<ModelDetail>(`/api/models/${id}`),
  generate: (
    id: string,
    body: { scenarios: ScenarioDraft[]; strategy: string; add_scenario_column: boolean; options: RunOptions },
  ) =>
    request<Job>(
      `/api/models/${id}/generate`,
      json({ ...body, scenarios: serializeScenarios(body.scenarios) }),
    ),
  generateFromCsv: (id: string, file: File, options: RunOptions & { na_values: string[] }) =>
    request<Job>(`/api/models/${id}/generate/conditions-csv`, form(file, options)),
  inspect: (id: string, file: File, options: ImputeOptions, signal?: AbortSignal) =>
    request<InspectReport>(`/api/models/${id}/impute/inspect`, form(file, options, signal)),
  impute: (id: string, file: File, options: ImputeOptions & RunOptions) =>
    request<Job>(`/api/models/${id}/impute`, form(file, options)),
  jobs: (modelId?: string) => request<Job[]>(`/api/jobs${modelId ? `?model_id=${modelId}` : ""}`),
  job: (id: string) => request<Job>(`/api/jobs/${id}`),
  cancel: (id: string) => request<Job>(`/api/jobs/${id}/cancel`, { method: "POST" }),
  remove: (id: string) => request<{ deleted: string }>(`/api/jobs/${id}`, { method: "DELETE" }),
  rows: (
    id: string,
    params: { table: "result" | "uncertainty"; offset: number; limit: number; sort?: string | null; desc?: boolean },
  ) => {
    const query = new URLSearchParams({
      table: params.table,
      offset: String(params.offset),
      limit: String(params.limit),
    });
    if (params.sort) {
      query.set("sort", params.sort);
      query.set("desc", String(Boolean(params.desc)));
    }
    return request<Page>(`/api/jobs/${id}/rows?${query}`);
  },
  downloadUrl: (id: string, table: "result" | "uncertainty" = "result") =>
    `${BASE}/api/jobs/${id}/download?table=${table}`,
};
