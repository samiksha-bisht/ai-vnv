/**
 * Theme-aware Recharts tooltip. Adapts to light/dark via CSS variables so every
 * chart's hover card matches the app surfaces (used by the phase breakdown and
 * the AI-summary charts).
 */

// Turn ENUM_STYLE tokens into readable text: "READY_WITH_MONITORING" -> "Ready with monitoring".
export function humanize(s) {
  if (typeof s !== 'string') return s;
  const t = s.trim();
  if (/^[A-Z0-9]+(?:_[A-Z0-9]+)+$/.test(t)) {
    const words = t.toLowerCase().replace(/_/g, ' ');
    return words.charAt(0).toUpperCase() + words.slice(1);
  }
  return s;
}

export function humanizeText(s) {
  return String(s == null ? '' : s).replace(/\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b/g,
    (m) => m.toLowerCase().replace(/_/g, ' '));
}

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
