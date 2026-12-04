import { humanize } from '../utils/formatters';

/**
 * Theme-aware Recharts tooltip. Adapts to light/dark via CSS variables so every
 * chart's hover card matches the app surfaces (used by the phase breakdown and
 * the AI-summary charts).
 */
export default function ChartTooltip({ active, payload, label, valueSuffix = '' }) {
  if (!active || !payload || !payload.length) return null;
  return (
    <div className="chart-tooltip">
      {label != null && label !== '' && <div className="chart-tooltip-label">{humanize(label)}</div>}
      {payload.map((p, i) => (
        <div key={i} className="chart-tooltip-row">
          <span className="chart-tooltip-dot" style={{ background: p.color || p.payload?.fill || 'var(--accent)' }} />
          <span className="chart-tooltip-val">
            {typeof p.value === 'number' ? `${p.value}${valueSuffix}` : humanize(p.value)}
          </span>
        </div>
      ))}
    </div>
  );
}
