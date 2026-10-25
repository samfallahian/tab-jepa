import { useEffect, useMemo, useRef, useState } from "react";
import { canonicalKey } from "../utils/conditions";
import { formatPercent } from "../utils/format";

interface Option {
  value: string;
  frequency: number;
}

interface Props {
  options: Option[];
  selected: string[];
  multiple: boolean;
  onChange: (values: string[]) => void;
  /** Canonical keys that the declared constraints allow; others are shown disabled. */
  allowed?: string[] | null;
  forbidden?: string[] | null;
  label: string;
}

/**
 * Choose categories from the model's fitted vocabulary.
 *
 * The text box only filters the list; there is no path by which a typed string can
 * become a value, so a condition can never name a category the model has not seen.
 */
export function CategoryPicker({ options, selected, multiple, onChange, allowed, forbidden, label }: Props) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const root = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const close = (event: MouseEvent) => {
      if (root.current && !root.current.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [open]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return q ? options.filter((o) => o.value.toLowerCase().includes(q)) : options;
  }, [options, query]);

  const isDisabled = (value: string) => {
    const key = canonicalKey(value);
    if (allowed && !allowed.includes(key)) return true;
    return Boolean(forbidden && forbidden.includes(key));
  };

  const toggle = (value: string) => {
    if (isDisabled(value)) return;
    if (!multiple) {
      onChange([value]);
      setOpen(false);
      setQuery("");
      return;
    }
    onChange(selected.includes(value) ? selected.filter((v) => v !== value) : [...selected, value]);
  };

  const summary =
    selected.length === 0
      ? "Choose…"
      : multiple
        ? selected.length <= 3
          ? selected.join(", ")
          : `${selected.slice(0, 2).join(", ")} and ${selected.length - 2} more`
        : selected[0];

  return (
    <div className="picker" ref={root}>
      <button
        type="button"
        className="picker-trigger"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={label}
        onClick={() => setOpen((v) => !v)}
      >
        <span className={selected.length ? "" : "muted"}>{summary}</span>
        <span aria-hidden className="picker-caret">▾</span>
      </button>
      {open && (
        <div className="picker-pop">
          {options.length > 8 && (
            <input
              autoFocus
              type="search"
              className="picker-search"
              placeholder={`Filter ${options.length} values`}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Escape") setOpen(false);
                if (e.key === "Enter" && filtered.length === 1) toggle(filtered[0].value);
              }}
            />
          )}
          {multiple && (
            <div className="picker-tools small">
              <button type="button" className="link" onClick={() => onChange(filtered.filter((o) => !isDisabled(o.value)).map((o) => o.value))}>
                Select {query ? "matches" : "all"}
              </button>
              <button type="button" className="link" onClick={() => onChange([])}>
                Clear
              </button>
            </div>
          )}
          <ul role="listbox" aria-multiselectable={multiple} className="picker-list">
            {filtered.length === 0 && <li className="picker-empty small">No value matches “{query}”.</li>}
            {filtered.map((option) => {
              const active = selected.includes(option.value);
              const disabled = isDisabled(option.value);
              return (
                <li key={option.value}>
                  <button
                    type="button"
                    role="option"
                    aria-selected={active}
                    disabled={disabled}
                    className={active ? "picker-option is-active" : "picker-option"}
                    onClick={() => toggle(option.value)}
                    title={disabled ? "Not compatible with the other conditions" : undefined}
                  >
                    {multiple && <span className="check" aria-hidden>{active ? "✓" : ""}</span>}
                    <span className="picker-value">{option.value}</span>
                    <span className="picker-share small">{formatPercent(option.frequency)}</span>
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </div>
  );
}
