// Shapes returned by the TabJEPA Studio backend (see webapp/backend/tabjepa_studio).
// Nothing here names a dataset or a column: every schema detail arrives at runtime.

export type Family = "numeric" | "discrete";

export interface ModelSummary {
  id: string;
  label: string;
  path: string;
  root: string;
  size_bytes: number;
  modified: string;
  error: string | null;
  dataset?: string;
  columns?: number;
  format_version?: number;
  supported?: boolean;
  flow_steps?: number;
  refinement_rounds?: number;
}

export interface Quantiles {
  p01: number | null;
  p05: number | null;
  p25: number | null;
  p50: number | null;
  p75: number | null;
  p95: number | null;
  p99: number | null;
  min: number | null;
  max: number | null;
}

export interface NumericDomain {
  min: number;
  max: number;
  declared_lower: number | null;
  declared_upper: number | null;
  decimals: number | null;
  step: number | null;
  integer: boolean;
}

export interface NumericReference {
  mean: number | null;
  std: number | null;
  quantiles: Quantiles;
  missing_rate: number | null;
  histogram: { edges: number[]; shares: number[] };
}

export interface DiscreteReference {
  shares: Record<string, number>;
  missing_rate: number | null;
}

export interface Column {
  name: string;
  kind: string;
  role: string;
  nullable: boolean;
  missing_semantics: string;
  transform: string;
  relationship_groups: string[];
  derived_from: string | null;
  family: Family;
  numeric?: NumericDomain;
  categories?: { value: string; frequency: number }[];
  reference: NumericReference | DiscreteReference;
}

export interface Constraint {
  name: string;
  kind: string; // derived_mapping | conditional_missing | (future kinds are passed through)
  parameters: Record<string, any>;
  severity: string;
  enforcement: string;
}

export interface ModelDetail extends Omit<ModelSummary, "columns"> {
  dataset: string;
  metadata: Record<string, string | number | boolean | null>;
  columns: Column[];
  constraints: Constraint[];
  derived: Record<string, { source: string; mapping: Record<string, string | number> }>;
  reference: { source: "holdout" | "quantile_grid"; path: string | null; rows: number; note: string };
  defaults: {
    generate: { flow_steps: number; refinement_rounds: number };
    impute: { flow_steps: number; refinement_rounds: number };
    seed: number;
    max_rejection_attempts: number;
  };
  limits: { max_rows: number; max_upload_mb: number };
}

// ------------------------------------------------------------------ conditions
export type Operator = "equals" | "in" | "between" | "missing";

export interface ConditionDraft {
  key: string; // client-side identity for React lists
  column: string;
  op: Operator;
  value?: string | number | null;
  values?: string[];
  weights?: number[] | null;
  min?: number | null;
  max?: number | null;
}

export interface ScenarioDraft {
  key: string;
  name: string;
  rows: number;
  conditions: ConditionDraft[];
}

export interface RunOptions {
  seed: number;
  flow_steps: number;
  refinement_rounds: number;
  max_rejection_attempts: number;
}

// ------------------------------------------------------------------ imputation
export interface InspectColumn {
  name: string;
  status: "modeled";
  kind: string;
  nullable: boolean;
  nulls: number;
  invalid: number;
  invalid_examples: string[];
  clamped: number;
  rounded: number;
  targets?: number;
}

export interface InspectReport {
  file: string;
  rows: number;
  columns: InspectColumn[];
  omitted: string[];
  extra: { name: string; status: "extra"; nulls: number }[];
  nullable_columns: string[];
  target_cells: number;
  rows_with_targets: number;
  errors: string[];
  warnings: string[];
  can_run: boolean;
  preview: { columns: string[]; rows: unknown[][] };
}

export interface ImputeOptions {
  na_values: string[];
  observed_null_columns: string[];
  invalid_policy: "error" | "impute";
  extra_columns: "keep" | "drop";
  completions_per_row: number;
}

// ------------------------------------------------------------------------ jobs
export type JobStatus = "queued" | "running" | "done" | "error" | "cancelled";

export interface NumericSummary {
  mean: number | null;
  std: number | null;
  quantiles: Quantiles;
  histogram: { edges: number[]; shares: number[] };
  reference?: {
    mean: number | null;
    std: number | null;
    quantiles: Quantiles;
    missing_rate: number | null;
    shares: number[];
  };
  std_ratio?: number | null;
}

export interface ColumnSummary extends Partial<NumericSummary> {
  name: string;
  kind: string;
  family: Family;
  count: number;
  missing: number;
  missing_rate: number;
  distinct: number;
  similarity: number | null;
  conditioned?: boolean;
  imputed?: number;
  categories?: { value: string; count: number; share: number; reference_share: number }[];
  other?: { categories: number; share: number; reference_share: number };
}

export interface Summary {
  overview: {
    rows: number;
    columns: number;
    modeled_columns: number;
    missing_cells: number;
    duplicate_rows: number;
    mean_similarity: number | null;
    reference: { source: string; path: string | null; rows: number; note: string };
    imputed_cells?: number;
    rows_with_imputations?: number;
    imputed_as_missing?: number;
  };
  columns: ColumnSummary[];
  imputed_columns: ColumnSummary[] | null;
  input?: { rows: number; target_cells: number; rows_with_targets: number; omitted: string[] };
}

export interface Job {
  id: string;
  kind: "generate" | "generate_csv" | "impute";
  model_id: string;
  model_label: string;
  dataset: string;
  params: Record<string, any>;
  status: JobStatus;
  progress: number;
  message: string;
  created: number;
  started: number | null;
  finished: number | null;
  elapsed: number | null;
  error: string | null;
  warnings: string[];
  constraint_report: {
    rows_drawn: number;
    model_calls: number;
    violations_before_repair: Record<string, number>;
    violations_after_repair: Record<string, number>;
    repairs: Record<string, number>;
    max_rejection_attempts_used: number;
  } | null;
  summary?: Summary | null;
  result_rows: number;
  result_columns: { name: string; kind: string | null; modeled: boolean }[];
  has_uncertainty: boolean;
  has_mask: boolean;
}

export interface Page {
  total: number;
  offset: number;
  limit: number;
  columns: string[];
  row_numbers: number[];
  rows: unknown[][];
  imputed: boolean[][] | null;
}

export interface Health {
  status: string;
  device: { torch?: string; resolved?: string; requested: string; error?: string; available?: Record<string, boolean> };
  model_dirs: string[];
  jobs_dir: string;
  loaded_models: string[];
  limits: { max_rows: number; chunk_rows: number; max_upload_mb: number };
}
