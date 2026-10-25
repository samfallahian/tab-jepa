import { useMemo, useState } from "react";
import type { Column, ConditionDraft, DiscreteReference, ModelDetail, NumericReference } from "../types";
import { formatNumber } from "../utils/format";
import { OPERATOR_LABELS } from "../utils/conditions";
import { Distribution, numericBars } from "./Distribution";

export const KIND_TAG: Record<string, string> = {
  continuous: "real",
  count: "int",
  categorical: "cat",
  boolean: "bool",
  ordinal: "ord",
};

export function referenceBars(column: Column, limit = 14) {
  if (column.family === "numeric") {
    const ref = column.reference as NumericReference;
    return numericBars(ref.histogram.edges, null, ref.histogram.shares);
  }
  const ref = column.reference as DiscreteReference;
  return (column.categories ?? [])
    .map((c) => ({ label: c.value, value: null, reference: ref.shares[c.value] ?? c.frequency }))
    .sort((a, b) => (b.reference ?? 0) - (a.reference ?? 0))
    .slice(0, limit);
}

export function domainText(column: Column): string {
  if (column.family === "numeric" && column.numeric) {
    return `${formatNumber(column.numeric.min)} – ${formatNumber(column.numeric.max)}`;
  }
  const n = column.categories?.length ?? 0;
  return `${n} ${n === 1 ? "value" : "values"}`;
}

export function conditionText(condition: ConditionDraft): string {
  switch (condition.op) {
    case "equals":
      return `${OPERATOR_LABELS.equals} ${condition.value ?? "…"}`;
    case "missing":
      return OPERATOR_LABELS.missing;
    case "in":
      return `${OPERATOR_LABELS.in} ${(condition.values ?? []).length} values`;
    case "between":
      return `${formatNumber(condition.min ?? null)} – ${formatNumber(condition.max ?? null)}`;
  }
}

interface Props {
  model: ModelDetail;
  conditions: ConditionDraft[] | null; // active scenario's conditions, null outside the generate view
  onPick: ((column: Column) => void) | null;
}

/** Every column of the checkpoint's schema, with its reference distribution. */
export function SchemaRail({ model, conditions, onPick }: Props) {
  const [query, setQuery] = useState("");
  const byColumn = useMemo(() => new Map((conditions ?? []).map((c) => [c.column, c])), [conditions]);
  const visible = model.columns.filter((c) => c.name.toLowerCase().includes(query.trim().toLowerCase()));
  return (
    <aside className="rail" aria-label="Schema">
      <div className="rail-head">
        <div>
          <h2>Schema</h2>
          <p className="muted small">
            {model.columns.length} columns, compared against{" "}
            {model.reference.source === "holdout"
              ? `${model.reference.rows.toLocaleString()} held-out rows`
              : "the training quantile grid"}
          </p>
        </div>
        {model.columns.length > 8 && (
          <input
            className="rail-search"
            type="search"
            placeholder="Find a column"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        )}
      </div>
      {onPick && <p className="rail-hint small">Select a column to add a condition to the active scenario.</p>}
      <ul className="rail-list">
        {visible.map((column) => {
          const condition = byColumn.get(column.name);
          const content = (
            <>
              <span className={`kind kind-${column.family}`}>{KIND_TAG[column.kind] ?? column.kind}</span>
              <span className="rail-name">
                <span className="rail-title">{column.name}</span>
                <span className="rail-meta small">
                  {condition ? <strong>{conditionText(condition)}</strong> : domainText(column)}
                  {column.nullable && <span title={`Nullable (${column.missing_semantics})`}>, nullable</span>}
                  {column.derived_from && <span title="Rebuilt from its source column">, follows {column.derived_from}</span>}
                  {column.role === "target" && <span>, target</span>}
                </span>
              </span>
              <span className="rail-spark">
                <Distribution bars={referenceBars(column)} height={28} compact title={`${column.name} reference distribution`} />
              </span>
            </>
          );
          return (
            <li key={column.name} className={condition ? "rail-item is-conditioned" : "rail-item"}>
              {onPick ? (
                <button type="button" className="rail-button" onClick={() => onPick(column)} aria-pressed={Boolean(condition)}>
                  {content}
                </button>
              ) : (
                <div className="rail-button is-static">{content}</div>
              )}
            </li>
          );
        })}
      </ul>
    </aside>
  );
}
