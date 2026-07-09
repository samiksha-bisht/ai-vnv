import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell,
} from 'recharts';
import { buildModuleCharts } from '../data/chartData';
import ChartTooltip from './ChartTooltip';

/* ── Shared chart styling ── */
const COLORS = { PASS: '#3a9a6b', WARNING: '#c08b2d', FAIL: '#c44a4a' };

const axisTick = { fontSize: 11, fill: 'var(--text-secondary)', fontFamily: "'Inter', sans-serif" };
const axisTickMono = { fontSize: 10, fill: 'var(--text-muted)', fontFamily: "'JetBrains Mono', monospace" };

function statusColor(s) {
  return COLORS[s] || COLORS.WARNING;
}

/**
 * Renders a vertical bar chart
 */
function VerticalBar({ chart }) {
  return (
    <ResponsiveContainer width="100%" height={180}>
      <BarChart data={chart.data} margin={{ left: 0, right: 8, top: 8, bottom: 4 }} barCategoryGap="24%">
        <XAxis
          dataKey="name" tick={axisTick}
          axisLine={{ stroke: 'var(--chart-grid)' }} tickLine={false}
        />
        <YAxis
          domain={chart.domain || [0, 'auto']}
          tick={axisTickMono} axisLine={false} tickLine={false}
          width={32}
        />
        <Tooltip
          content={<ChartTooltip valueSuffix={chart.unit || ''} />}
          cursor={{ fill: 'var(--chart-cursor)', radius: 4 }}
        />
        <Bar dataKey="value" radius={[5, 5, 0, 0]} maxBarSize={36}>
          {chart.data.map((d, i) => (
            <Cell key={i} fill={d.fill || '#5b8def'} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/**
 * Renders a horizontal bar chart (good for category comparisons)
 */
function HorizontalBar({ chart }) {
  return (
    <ResponsiveContainer width="100%" height={Math.max(140, chart.data.length * 32 + 24)}>
      <BarChart
        data={chart.data} layout="vertical"
        margin={{ left: 4, right: 16, top: 6, bottom: 4 }}
        barCategoryGap="16%"
      >
        <XAxis
          type="number" domain={chart.domain || [0, 'auto']}
          tick={axisTickMono}
          axisLine={{ stroke: 'var(--chart-grid)' }} tickLine={false}
        />
        <YAxis
          type="category" dataKey="name" width={100}
          tick={axisTick} axisLine={false} tickLine={false}
        />
        <Tooltip
          content={<ChartTooltip valueSuffix={chart.unit || ''} />}
          cursor={{ fill: 'var(--chart-cursor)', radius: 4 }}
        />
        <Bar dataKey="value" radius={[0, 5, 5, 0]} maxBarSize={14}>
          {chart.data.map((d, i) => (
            <Cell key={i} fill={d.fill || statusColor(d.status)} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/**
 * ModuleCharts — renders all charts for a given module.
 * Dynamically built from actual result data — nothing hardcoded.
 */
export default function ModuleCharts({ moduleId, result, metricsData }) {
  const charts = buildModuleCharts(moduleId, result, metricsData);
  if (!charts || charts.length === 0) return null;

  return (
    <div className="detail-section">
      <div className="detail-section-title">Charts</div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
        {charts.map((chart, i) => (
          <div key={i} className="module-chart-card">
            <div className="module-chart-title">{chart.title}</div>
            {chart.type === 'bar' && <VerticalBar chart={chart} />}
            {chart.type === 'horizontalBar' && <HorizontalBar chart={chart} />}
          </div>
        ))}
      </div>
    </div>
  );
}
