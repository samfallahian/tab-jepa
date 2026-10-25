import { formatNumber, formatPercent } from "../utils/format";

export interface Bar {
  label: string;
  value: number | null; // share in the generated/imputed output (null = not available)
  reference: number | null; // share in the reference data
}

interface Props {
  bars: Bar[];
  height?: number;
  compact?: boolean;
  title?: string;
}

/**
 * Paired distribution bars: the reference is drawn as a pale full-width column, the
 * output as a narrower solid column inside it, so over- and under-representation
 * read at a glance without a legend on every chart.
 */
export function Distribution({ bars, height = 96, compact = false, title }: Props) {
  if (bars.length === 0) return null;
  const peak = Math.max(1e-9, ...bars.map((b) => Math.max(b.value ?? 0, b.reference ?? 0)));
  const width = 100;
  const slot = width / bars.length;
  const gap = compact ? 0.12 : 0.18;
  return (
    <svg
      className={compact ? "dist dist-compact" : "dist"}
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      role="img"
      aria-label={title ?? "Distribution"}
    >
      {bars.map((bar, index) => {
        const x = index * slot;
        const refHeight = ((bar.reference ?? 0) / peak) * (height - 2);
        const valHeight = ((bar.value ?? 0) / peak) * (height - 2);
        const tip =
          `${bar.label}\n` +
          (bar.value !== null ? `output ${formatPercent(bar.value)}` : "") +
          (bar.reference !== null ? `  reference ${formatPercent(bar.reference)}` : "");
        return (
          <g key={index}>
            <title>{tip}</title>
            {bar.reference !== null && (
              <rect
                className="dist-ref"
                x={x + slot * gap * 0.5}
                width={slot * (1 - gap)}
                y={height - refHeight}
                height={refHeight}
              />
            )}
            {bar.value !== null && (
              <rect
                className="dist-val"
                x={x + slot * (0.5 - (1 - gap) * 0.28)}
                width={slot * (1 - gap) * 0.56}
                y={height - valHeight}
                height={valHeight}
              />
            )}
          </g>
        );
      })}
    </svg>
  );
}

/** Build bars for a numeric histogram, labelling each bin by its interval. */
export function numericBars(edges: number[], values: number[] | null, reference: number[] | null): Bar[] {
  const bars: Bar[] = [];
  for (let i = 0; i < edges.length - 1; i += 1) {
    bars.push({
      label: `${formatNumber(edges[i])} – ${formatNumber(edges[i + 1])}`,
      value: values ? values[i] ?? 0 : null,
      reference: reference ? reference[i] ?? 0 : null,
    });
  }
  return bars;
}
