import { useEffect, useState } from "react";
import type { Column, ConditionDraft, ModelDetail, NumericReference, Operator, ScenarioDraft } from "../types";
import {
  OPERATOR_LABELS,
  canonicalKey,
  changeOperator,
  conditionError,
  numericError,
  operatorsFor,
  restrictionFor,
} from "../utils/conditions";
import { formatNumber, formatPercent } from "../utils/format";
import { CategoryPicker } from "./CategoryPicker";

interface NumberFieldProps {
  column: Column;
  value: number | null | undefined;
  onChange: (value: number | null) => void;
  label: string;
}

/** A number input bounded to the column's domain and output precision. */
export function NumberField({ column, value, onChange, label }: NumberFieldProps) {
  const domain = column.numeric!;
  const [text, setText] = useState(value === null || value === undefined ? "" : String(value));
  useEffect(() => {
    if (value === null || value === undefined) return;
    if (Number(text) !== value) setText(String(value));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value]);
  const error = text === "" ? null : numericError(column, text, label);
  return (
    <input
      type="number"
      inputMode="decimal"
      className={error ? "num is-invalid" : "num"}
      aria-label={label}
      aria-invalid={Boolean(error)}
      title={error ?? undefined}
      min={domain.min}
      max={domain.max}
      step={domain.step ?? "any"}
      value={text}
      onChange={(e) => {
        setText(e.target.value);
        onChange(e.target.value === "" ? null : Number(e.target.value));
      }}
    />
  );
}

interface Props {
  model: ModelDetail;
  scenario: ScenarioDraft;
  condition: ConditionDraft;
  onChange: (next: ConditionDraft) => void;
  onRemove: () => void;
}

export function ConditionEditor({ model, scenario, condition, onChange, onRemove }: Props) {
  const column = model.columns.find((c) => c.name === condition.column)!;
  const restriction = restrictionFor(model, scenario, column.name);
  const error = conditionError(model, scenario, condition);
  const ops = operatorsFor(column);

  const hint = (() => {
    if (restriction.mustBeMissing) return restriction.mustBeMissing;
    if (restriction.allowed) return `${restriction.allowed.reason}: ${restriction.allowed.values.join(", ")}`;
    if (column.family === "numeric") {
      const q = (column.reference as NumericReference).quantiles;
      const d = column.numeric!;
      const precision =
        d.decimals === null ? "any precision" : d.decimals === 0 ? "whole numbers" : `${d.decimals} decimal places`;
      return `Allowed ${formatNumber(d.min)} – ${formatNumber(d.max)}, ${precision}. Reference quartiles ${formatNumber(q.p25)}, ${formatNumber(q.p50)}, ${formatNumber(q.p75)}.`;
    }
    if (condition.op === "in") {
      return condition.weights
        ? "Rows are split across the chosen values by your proportions."
        : "Rows are split across the chosen values by their training frequencies.";
    }
    return `${column.categories?.length ?? 0} values in the model's vocabulary.`;
  })();

  const setOp = (op: Operator) => onChange(changeOperator(column, condition, op));

  const categoryOptions = column.categories ?? [];
  const values = condition.op === "in" ? condition.values ?? [] : condition.value != null ? [String(condition.value)] : [];

  return (
    <div className={error ? "cond is-invalid" : "cond"}>
      <div className="cond-row">
        <span className="cond-col" title={`${column.kind}${column.nullable ? ", nullable" : ""}`}>
          {column.name}
        </span>
        <select
          className="cond-op"
          aria-label={`Operator for ${column.name}`}
          value={condition.op}
          onChange={(e) => setOp(e.target.value as Operator)}
        >
          {ops.map((op) => (
            <option key={op} value={op}>
              {OPERATOR_LABELS[op]}
            </option>
          ))}
        </select>
        <div className="cond-value">
          {condition.op === "missing" && <span className="muted small">no value</span>}
          {column.family === "discrete" && (condition.op === "equals" || condition.op === "in") && (
            <CategoryPicker
              label={`Values for ${column.name}`}
              options={categoryOptions}
              selected={values}
              multiple={condition.op === "in"}
              allowed={restriction.allowed?.values ?? null}
              forbidden={restriction.forbidden?.values ?? null}
              onChange={(next) =>
                condition.op === "in"
                  ? onChange({
                      ...condition,
                      values: next,
                      weights: condition.weights
                        ? next.map((v) => {
                            const old = (condition.values ?? []).indexOf(v);
                            return old >= 0 ? condition.weights![old] ?? 1 : 1;
                          })
                        : null,
                    })
                  : onChange({ ...condition, value: next[0] ?? null })
              }
            />
          )}
          {column.family === "numeric" && condition.op === "equals" && (
            <NumberField
              column={column}
              label={`Value for ${column.name}`}
              value={condition.value as number | null}
              onChange={(value) => onChange({ ...condition, value })}
            />
          )}
          {column.family === "numeric" && condition.op === "between" && (
            <span className="range">
              <NumberField
                column={column}
                label={`Minimum for ${column.name}`}
                value={condition.min}
                onChange={(min) => onChange({ ...condition, min })}
              />
              <span className="muted">to</span>
              <NumberField
                column={column}
                label={`Maximum for ${column.name}`}
                value={condition.max}
                onChange={(max) => onChange({ ...condition, max })}
              />
            </span>
          )}
        </div>
        <button type="button" className="icon-button" onClick={onRemove} aria-label={`Remove condition on ${column.name}`}>
          ×
        </button>
      </div>
      {condition.op === "in" && values.length > 0 && (
        <div className="weights">
          <label className="small">
            <input
              type="checkbox"
              checked={Boolean(condition.weights)}
              onChange={(e) =>
                onChange({ ...condition, weights: e.target.checked ? values.map(() => 1) : null })
              }
            />{" "}
            Set proportions myself
          </label>
          {condition.weights && (
            <div className="weight-grid">
              {values.map((value, index) => {
                const total = condition.weights!.reduce((a, b) => a + (b > 0 ? b : 0), 0);
                const share = total > 0 ? (condition.weights![index] ?? 0) / total : 0;
                return (
                  <label key={canonicalKey(value)} className="weight">
                    <span className="weight-name">{value}</span>
                    <input
                      type="number"
                      min={0}
                      step="any"
                      aria-label={`Weight for ${value}`}
                      value={condition.weights![index] ?? 0}
                      onChange={(e) => {
                        const weights = [...condition.weights!];
                        weights[index] = Number(e.target.value);
                        onChange({ ...condition, weights });
                      }}
                    />
                    <span className="muted small">{formatPercent(share, 0)}</span>
                  </label>
                );
              })}
            </div>
          )}
        </div>
      )}
      <p className={error ? "cond-hint is-error small" : "cond-hint small"}>{error ?? hint}</p>
    </div>
  );
}
