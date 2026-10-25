import type { RunOptions } from "../types";

interface Props {
  options: RunOptions;
  defaults: RunOptions;
  onChange: (options: RunOptions) => void;
  note?: string;
}

const FIELDS: { key: keyof RunOptions; label: string; help: string; min: number; max: number }[] = [
  { key: "seed", label: "Seed", help: "Same seed, settings and data give the same rows.", min: 0, max: 2147483647 },
  { key: "flow_steps", label: "Flow steps", help: "Euler steps of the flow integration. More is slower and usually more faithful.", min: 0, max: 4096 },
  { key: "refinement_rounds", label: "Refinement rounds", help: "Extra re-decoding passes that improve cross-column structure; each costs one more flow integration.", min: 0, max: 16 },
  { key: "max_rejection_attempts", label: "Resampling attempts", help: "How many times rows that break a hard constraint are redrawn before the run fails.", min: 0, max: 100 },
];

/** Sampler settings, collapsed by default and pre-filled from the checkpoint's config. */
export function RunOptionsFields({ options, defaults, onChange, note }: Props) {
  const changed = FIELDS.some((f) => options[f.key] !== defaults[f.key]);
  return (
    <details className="options">
      <summary>
        Sampler settings <span className="muted small">{changed ? "custom" : "checkpoint defaults"}</span>
      </summary>
      <div className="options-grid">
        {FIELDS.map((field) => (
          <label key={field.key} className="field">
            <span className="field-label">{field.label}</span>
            <input
              type="number"
              min={field.min}
              max={field.max}
              step={1}
              value={Number.isFinite(options[field.key]) ? options[field.key] : ""}
              onChange={(e) => onChange({ ...options, [field.key]: e.target.value === "" ? NaN : Math.trunc(Number(e.target.value)) })}
            />
            <span className="field-help small">{field.help}</span>
          </label>
        ))}
      </div>
      <div className="options-foot small">
        {note && <span className="muted">{note} </span>}
        {changed && (
          <button type="button" className="link" onClick={() => onChange(defaults)}>
            Restore defaults
          </button>
        )}
      </div>
    </details>
  );
}

export function optionsError(options: RunOptions): string | null {
  for (const field of FIELDS) {
    const value = options[field.key];
    if (!Number.isInteger(value) || value < field.min || value > field.max) {
      return `${field.label} must be a whole number from ${field.min} to ${field.max}`;
    }
  }
  return null;
}
