/** A number with its label underneath; used for the headline figures of a report. */
export function Figure({ value, label }: { value: string; label: string }) {
  return (
    <div className="figure">
      <span className="figure-value">{value}</span>
      <span className="figure-label small">{label}</span>
    </div>
  );
}
