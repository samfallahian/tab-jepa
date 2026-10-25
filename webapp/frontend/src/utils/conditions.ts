// Client-side mirror of the backend's condition rules (tabjepa_studio/conditions.py).
//
// The backend re-validates everything; this module exists so the UI can make invalid
// conditions impossible to express in the first place: categories are chosen from the
// fitted vocabulary, numbers are bounded to the column's domain and precision, the
// "missing" operator only exists for nullable columns, and declared constraints
// (derived mappings, conditional missingness) restrict the remaining choices.

import type { Column, ConditionDraft, ModelDetail, Operator, ScenarioDraft } from "../types";

/** Same equivalence as tabjepa.canonical.canonical_key: 13, 13.0 and "13" are equal. */
export function canonicalKey(value: unknown): string {
  if (value === null || value === undefined) return "";
  // JS prints 13.0 as "13" and 0.5 as "0.5", matching Python's int()/repr() split.
  if (typeof value === "number") return String(value);
  const text = String(value).trim();
  if (text !== "" && Number.isFinite(Number(text))) return String(Number(text));
  return text;
}

export function operatorsFor(column: Column): Operator[] {
  const ops: Operator[] = column.family === "numeric" ? ["equals", "between"] : ["equals", "in"];
  if (column.nullable) ops.push("missing");
  return ops;
}

export const OPERATOR_LABELS: Record<Operator, string> = {
  equals: "is",
  in: "is one of",
  between: "is between",
  missing: "is missing",
};

export function decimalsOf(column: Column): number | null {
  return column.numeric?.decimals ?? null;
}

/** Round to the column's output precision (no-op when precision is unrestricted). */
export function snap(column: Column, value: number): number {
  const decimals = decimalsOf(column);
  if (decimals === null) return value;
  const factor = 10 ** decimals;
  return Math.round(value * factor) / factor;
}

export function clampToDomain(column: Column, value: number): number {
  const domain = column.numeric!;
  return Math.min(domain.max, Math.max(domain.min, value));
}

function hasTooManyDecimals(column: Column, value: number): boolean {
  const decimals = decimalsOf(column);
  if (decimals === null) return false;
  return Math.abs(snap(column, value) - value) > 1e-9;
}

export function numericError(column: Column, value: unknown, label = "Value"): string | null {
  if (value === null || value === undefined || value === "") return `${label} is required`;
  const number = Number(value);
  if (!Number.isFinite(number)) return `${label} must be a number`;
  const domain = column.numeric!;
  if (hasTooManyDecimals(column, number)) {
    const d = domain.decimals ?? 0;
    return d === 0 ? `${label} must be a whole number` : `${label} allows at most ${d} decimal places`;
  }
  if (number < domain.min - 1e-9 || number > domain.max + 1e-9) {
    return `${label} must lie in the training range ${domain.min} – ${domain.max}`;
  }
  return null;
}

/** Most common category, or the median rounded onto the column's grid. */
export function newCondition(column: Column, key: string): ConditionDraft {
  if (column.family === "discrete") {
    return { key, column: column.name, op: "equals", value: column.categories?.[0]?.value ?? null };
  }
  const reference = column.reference as { quantiles?: { p50: number | null } };
  const median = reference.quantiles?.p50 ?? (column.numeric!.min + column.numeric!.max) / 2;
  return { key, column: column.name, op: "equals", value: clampToDomain(column, snap(column, median)) };
}

/** Switch operator while keeping as much of the current value as makes sense. */
export function changeOperator(column: Column, condition: ConditionDraft, op: Operator): ConditionDraft {
  const next: ConditionDraft = { key: condition.key, column: condition.column, op };
  if (op === "equals") {
    next.value =
      condition.value ?? condition.values?.[0] ?? (column.family === "numeric" ? condition.min : null) ?? newCondition(column, "").value;
  } else if (op === "in") {
    const start = condition.op === "equals" && condition.value != null ? [String(condition.value)] : [];
    next.values = start;
    next.weights = null;
  } else if (op === "between") {
    const q = (column.reference as { quantiles?: { p25: number | null; p75: number | null } }).quantiles;
    next.min = clampToDomain(column, snap(column, q?.p25 ?? column.numeric!.min));
    next.max = clampToDomain(column, snap(column, q?.p75 ?? column.numeric!.max));
  }
  return next;
}

// ------------------------------------------------------------- constraints
export interface Restriction {
  /** The column must be conditioned as missing (or left free). */
  mustBeMissing?: string;
  /** Only these canonical values are compatible with the other conditions. */
  allowed?: { values: string[]; reason: string };
  /** Values that would force *another* conditioned column to be missing. */
  forbidden?: { values: string[]; reason: string };
}

function possibleValues(condition: ConditionDraft | undefined): string[] | null {
  if (!condition) return null;
  if (condition.op === "missing") return [""];
  if (condition.op === "equals") return condition.value == null ? null : [canonicalKey(condition.value)];
  if (condition.op === "in") return (condition.values ?? []).map(canonicalKey);
  return null;
}

/** Declared relationships as (source, target, mapping) triples, including learned derived mappings. */
function mappings(model: ModelDetail): { source: string; target: string; mapping: Record<string, unknown>; name: string }[] {
  const out: { source: string; target: string; mapping: Record<string, unknown>; name: string }[] = [];
  const declared = new Set<string>();
  for (const constraint of model.constraints) {
    if (constraint.kind !== "derived_mapping") continue;
    const p = constraint.parameters;
    out.push({ source: String(p.source), target: String(p.target), mapping: p.mapping ?? {}, name: constraint.name });
    declared.add(String(p.target));
  }
  for (const [target, state] of Object.entries(model.derived)) {
    if (!declared.has(target)) out.push({ source: state.source, target, mapping: state.mapping, name: `derived ${target}` });
  }
  return out;
}

/** What the other conditions in ``scenario`` imply for ``column``. */
export function restrictionFor(model: ModelDetail, scenario: ScenarioDraft, column: string): Restriction {
  const byColumn = new Map(scenario.conditions.map((c) => [c.column, c]));
  const restriction: Restriction = {};
  for (const constraint of model.constraints) {
    if (constraint.kind !== "conditional_missing") continue;
    const p = constraint.parameters;
    const source = String(p.if?.column);
    const target = String(p.target);
    const trigger = canonicalKey(p.if?.equals);
    if (target === column) {
      const sourceCondition = byColumn.get(source);
      const values = possibleValues(sourceCondition);
      if (values && values.includes(trigger)) {
        restriction.mustBeMissing = `${source} = ${p.if?.equals} requires ${target} to be missing (${constraint.name})`;
      } else if (sourceCondition?.op === "between") {
        // A numeric trigger inside the range could be assigned to some rows.
        const number = Number(p.if?.equals);
        if (Number.isFinite(number) && Number(sourceCondition.min) <= number && number <= Number(sourceCondition.max)) {
          restriction.mustBeMissing = `the range for ${source} includes ${p.if?.equals}, which requires ${target} to be missing (${constraint.name}); exclude it from the range`;
        }
      }
    }
    if (source === column) {
      const targetCondition = byColumn.get(target);
      if (targetCondition && targetCondition.op !== "missing") {
        restriction.forbidden = {
          values: [...(restriction.forbidden?.values ?? []), trigger],
          reason: `${column} = ${p.if?.equals} would require ${target} to be missing (${constraint.name})`,
        };
      }
    }
  }
  for (const m of mappings(model)) {
    if (m.target !== column) continue;
    const values = possibleValues(byColumn.get(m.source));
    if (!values) continue;
    const lookup = new Map(Object.entries(m.mapping).map(([k, v]) => [canonicalKey(k), canonicalKey(v)]));
    const implied = [...new Set(values.map((v) => lookup.get(v)).filter((v): v is string => v !== undefined))];
    if (implied.length) {
      restriction.allowed = { values: implied, reason: `${column} follows ${m.source} (${m.name})` };
    }
  }
  return restriction;
}

export function conditionError(model: ModelDetail, scenario: ScenarioDraft, condition: ConditionDraft): string | null {
  const column = model.columns.find((c) => c.name === condition.column);
  if (!column) return `Unknown column ${condition.column}`;
  const restriction = restrictionFor(model, scenario, column.name);
  if (condition.op === "missing") {
    return column.nullable ? null : `${column.name} is not nullable`;
  }
  if (restriction.mustBeMissing) return restriction.mustBeMissing;
  if (column.family === "numeric") {
    if (condition.op === "equals") {
      const error = numericError(column, condition.value);
      if (error) return error;
    } else if (condition.op === "between") {
      const error = numericError(column, condition.min, "Minimum") ?? numericError(column, condition.max, "Maximum");
      if (error) return error;
      if (Number(condition.min) > Number(condition.max)) return "Minimum is greater than maximum";
    } else {
      return `“${condition.op}” is not available for numeric columns`;
    }
    if (restriction.allowed && condition.op === "equals" && !restriction.allowed.values.includes(canonicalKey(condition.value))) {
      return `${restriction.allowed.reason}: must be ${restriction.allowed.values.join(" or ")}`;
    }
    if (restriction.allowed && condition.op === "between") {
      const ok = restriction.allowed.values.every((v) => Number(v) >= Number(condition.min) && Number(v) <= Number(condition.max));
      if (!ok) return `${restriction.allowed.reason}: the range must include ${restriction.allowed.values.join(", ")}`;
    }
    return null;
  }
  const vocabulary = new Set((column.categories ?? []).map((c) => canonicalKey(c.value)));
  const chosen =
    condition.op === "equals" ? [condition.value] : condition.op === "in" ? condition.values ?? [] : [];
  if (condition.op !== "equals" && condition.op !== "in") return `“${condition.op}” is not available for this column`;
  if (chosen.length === 0 || chosen[0] === null || chosen[0] === undefined) return "Choose a value";
  const unknown = chosen.filter((v) => !vocabulary.has(canonicalKey(v)));
  if (unknown.length) return `Not in the model's vocabulary: ${unknown.join(", ")}`;
  if (restriction.allowed) {
    const bad = chosen.filter((v) => !restriction.allowed!.values.includes(canonicalKey(v)));
    if (bad.length) return `${restriction.allowed.reason}: must be ${restriction.allowed.values.join(" or ")}`;
  }
  if (restriction.forbidden) {
    const bad = chosen.filter((v) => restriction.forbidden!.values.includes(canonicalKey(v)));
    if (bad.length) return restriction.forbidden.reason;
  }
  if (condition.op === "in" && condition.weights) {
    if (condition.weights.length !== chosen.length) return "Give one weight per value";
    if (condition.weights.some((w) => !(w >= 0))) return "Weights must be zero or positive";
    if (!condition.weights.some((w) => w > 0)) return "At least one weight must be positive";
  }
  return null;
}

export function scenarioErrors(model: ModelDetail, scenario: ScenarioDraft): string[] {
  const errors: string[] = [];
  if (!Number.isInteger(scenario.rows) || scenario.rows <= 0) errors.push("Rows must be a positive whole number");
  const seen = new Set<string>();
  for (const condition of scenario.conditions) {
    if (seen.has(condition.column)) errors.push(`${condition.column} is conditioned twice`);
    seen.add(condition.column);
    const error = conditionError(model, scenario, condition);
    if (error) errors.push(`${condition.column}: ${error}`);
  }
  return errors;
}
