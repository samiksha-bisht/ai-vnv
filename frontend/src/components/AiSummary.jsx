import { useState, useEffect, useCallback } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import { AiMagicIcon, RefreshIcon, Alert02Icon, CheckmarkCircle01Icon, InformationCircleIcon } from '@hugeicons/core-free-icons';
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell, CartesianGrid, LabelList,
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis,
} from 'recharts';
import { renderMarkdown } from '../utils/markdown';
import ChartTooltip, { humanize, humanizeText } from './ChartTooltip';

const TONE_COLOR = {
  positive: 'var(--status-pass)',
  warning: 'var(--status-warning)',
  critical: 'var(--status-fail)',
  neutral: 'var(--text-secondary)',
};

const barColor = (v) => (v >= 80 ? 'var(--status-pass)' : v >= 55 ? 'var(--status-warning)' : 'var(--status-fail)');

function SummaryChart({ chart }) {
  if (!chart?.data?.length) return null;
  const data = chart.data
    .filter((d) => typeof d.value === 'number')
    .map((d) => ({ name: humanize(String(d.name)), value: parseFloat(Number(d.value).toFixed(1)) }));
  if (!data.length) return null;

  return (
    <div className="ai-chart">
      <div className="ai-chart-title">{chart.title}</div>
      <div style={{ width: '100%', height: 230 }}>
        <ResponsiveContainer width="100%" height="100%">
          {chart.type === 'radar' ? (
            <RadarChart data={data} outerRadius="70%">
              <PolarGrid stroke="var(--chart-grid)" />
              <PolarAngleAxis dataKey="name" tick={{ fontSize: 10, fill: 'var(--text-secondary)' }} />
              <PolarRadiusAxis domain={[0, 100]} tick={{ fontSize: 9, fill: 'var(--text-muted)' }} axisLine={false} />
              <Radar dataKey="value" stroke="var(--accent)" fill="var(--accent)" fillOpacity={0.28} />
              <Tooltip content={<ChartTooltip />} />
            </RadarChart>
          ) : (
            <BarChart data={data} margin={{ left: -8, right: 8, top: 18, bottom: 4 }}>
              <CartesianGrid vertical={false} stroke="var(--chart-grid)" />
              <XAxis dataKey="name" tick={{ fontSize: 10, fill: 'var(--text-secondary)' }} tickLine={false}
                axisLine={{ stroke: 'var(--chart-grid)' }} interval={0} angle={data.length > 4 ? -14 : 0}
                textAnchor={data.length > 4 ? 'end' : 'middle'} height={data.length > 4 ? 50 : 24} />
              <YAxis domain={[0, 100]} tick={{ fontSize: 10, fill: 'var(--text-muted)' }} width={30} axisLine={false} tickLine={false} />
              <Tooltip content={<ChartTooltip />} cursor={{ fill: 'var(--chart-cursor)' }} />
              <Bar dataKey="value" radius={[6, 6, 0, 0]} maxBarSize={44}>
                {data.map((e, i) => <Cell key={i} fill={barColor(e.value)} />)}
                <LabelList dataKey="value" position="top" style={{ fill: 'var(--text-secondary)', fontSize: 10, fontFamily: "'JetBrains Mono', monospace" }} />
              </Bar>
            </BarChart>
          )}
        </ResponsiveContainer>
      </div>
    </div>
  );
}

/**
 * AI-generated executive summary. All narrative content, highlights and charts
 * are produced dynamically by Gemini from the raw pipeline results — there is no
 * rule-based scoring logic in this component.
 */
export default function AiSummary({ data, isRunning, apiBase = '', cachedSummary = null, onSummaryLoaded = null }) {
  const [state, setState] = useState('idle'); // idle|loading|ready|error|disabled
  const [summary, setSummary] = useState(null);
  const [message, setMessage] = useState('');

  const hasResults = !!(data && data.overall_score !== undefined);

  const fetchSummary = useCallback(async (refresh = false) => {
    setState('loading');
    try {
      const res = await fetch(`${apiBase}/api/summary${refresh ? '?refresh=1' : ''}`);
      const body = await res.json().catch(() => ({}));
      if (res.status === 503) { setState('disabled'); setMessage(body.message || ''); return; }
      if (!res.ok) { setState('error'); setMessage(body.message || 'Failed to generate summary.'); return; }
      setSummary(body);
      setState('ready');
      // Notify parent so it can cache this summary per system name
      if (onSummaryLoaded) onSummaryLoaded(body);
    } catch {
      setState('error');
      setMessage('Cannot reach the server to generate the AI summary.');
    }
  }, [apiBase, onSummaryLoaded]);

  // If a cached summary is provided (history item), use it directly
  useEffect(() => {
    if (cachedSummary) {
      setSummary(cachedSummary);
      setState('ready');
    }
  }, [cachedSummary]);

  useEffect(() => {
    // Only fetch from API if no cached summary is available
    if (hasResults && !isRunning && !cachedSummary) fetchSummary(false);
  }, [hasResults, isRunning, fetchSummary, cachedSummary]);

  if (!hasResults && !isRunning) return null;

  const badge = (
    <div className="ai-summary-badge"><HugeiconsIcon icon={AiMagicIcon} size={15} /> AI Executive Summary</div>
  );

  // Loading / running skeleton
  if (isRunning || state === 'loading' || state === 'idle') {
    return (
      <div className="executive-summary acrylic ai-summary">
        <div className="ai-summary-head">{badge}</div>
        <div className="skeleton skeleton-text" style={{ width: 300, height: 26, margin: '6px 0 18px' }} />
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit,minmax(120px,1fr))', gap: 12, marginBottom: 20 }}>
          {[0, 1, 2, 3].map(i => <div key={i} className="skeleton skeleton-box" style={{ height: 74 }} />)}
        </div>
        <div className="skeleton skeleton-text" />
        <div className="skeleton skeleton-text medium" />
        <div className="skeleton skeleton-text short" />
      </div>
    );
  }

  if (state === 'disabled' || state === 'error') {
    const disabled = state === 'disabled';
    return (
      <div className="executive-summary acrylic ai-summary">
        <div className="ai-summary-head">
          {badge}
          <button className="btn btn-ghost btn-sm" onClick={() => fetchSummary(true)}>
            <HugeiconsIcon icon={RefreshIcon} size={14} /> Retry
          </button>
        </div>
        <div className="ai-summary-notice" style={{ color: disabled ? 'var(--text-secondary)' : 'var(--status-fail)' }}>
          <HugeiconsIcon icon={Alert02Icon} size={16} />
          <span>{message || (disabled ? 'AI summary is not configured.' : 'AI summary failed.')}</span>
        </div>
        {disabled && (
          <p className="ai-summary-hint">
            Add <code>GEMINI_API_KEY</code> to <code>ai-vnv/.env</code> and restart the server to enable a
            fully dynamic, model-generated executive summary. The detailed report below is available regardless.
          </p>
        )}
      </div>
    );
  }

  // Ready
  const s = summary || {};
  const tone = TONE_COLOR[s.tone] || 'var(--text-secondary)';
  const verdictIcon = s.tone === 'positive' ? CheckmarkCircle01Icon : s.tone === 'critical' ? Alert02Icon : InformationCircleIcon;
  const highlights = Array.isArray(s.highlights) ? s.highlights : [];
  const charts = Array.isArray(s.charts) ? s.charts : [];

  const bulletBlock = (title, items, color, icon) =>
    Array.isArray(items) && items.length > 0 && (
      <div className="ai-bullets" style={{ borderColor: color }}>
        <div className="ai-bullets-title" style={{ color }}>
          {icon && <HugeiconsIcon icon={icon} size={14} />}{title}
        </div>
        <ul>{items.map((it, i) => <li key={i}>{humanizeText(it)}</li>)}</ul>
      </div>
    );

  return (
    <div className="executive-summary acrylic ai-summary">
      <div className="ai-summary-head">
        {badge}
        <button className="btn btn-ghost btn-sm" onClick={() => fetchSummary(true)} title="Regenerate">
          <HugeiconsIcon icon={RefreshIcon} size={14} /> Regenerate
        </button>
      </div>

      {/* Verdict banner (readiness status) */}
      {(s.headline || s.verdict) && (
        <div className="ai-verdict" style={{ '--tone': tone }}>
          <div className="ai-verdict-icon" style={{ color: tone, background: `color-mix(in srgb, ${tone} 14%, transparent)` }}>
            <HugeiconsIcon icon={verdictIcon} size={22} />
          </div>
          <div className="ai-verdict-text">
            {s.headline && <div className="ai-verdict-headline">{humanizeText(s.headline)}</div>}
            {s.verdict && <span className="ai-verdict-chip" style={{ color: tone, borderColor: tone }}>{humanize(s.verdict)}</span>}
          </div>
        </div>
      )}

      {highlights.length > 0 && (
        <div className="ai-highlights">
          {highlights.map((h, i) => (
            <div key={i} className="ai-highlight">
              <div className="ai-highlight-value" style={{ color: TONE_COLOR[h.tone] || 'var(--text-primary)' }}>{humanize(h.value)}</div>
              <div className="ai-highlight-label">{humanizeText(h.label)}</div>
            </div>
          ))}
        </div>
      )}

      {s.narrative && (
        <div className="ai-narrative markdown-body"
          dangerouslySetInnerHTML={{ __html: renderMarkdown(humanizeText(s.narrative)) }} />
      )}

      {(Array.isArray(s.strengths) || Array.isArray(s.concerns) || Array.isArray(s.next_steps)) && (
        <div className="ai-bullets-grid">
          {bulletBlock('Strengths', s.strengths, 'var(--status-pass)', CheckmarkCircle01Icon)}
          {bulletBlock('Concerns', s.concerns, 'var(--status-warning)', Alert02Icon)}
          {bulletBlock('Next Steps', s.next_steps, 'var(--accent)', InformationCircleIcon)}
        </div>
      )}

      {charts.length > 0 && (
        <div className="ai-charts-grid">
          {charts.slice(0, 2).map((c, i) => <SummaryChart key={i} chart={c} />)}
        </div>
      )}
    </div>
  );
}
