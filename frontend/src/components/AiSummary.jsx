import { useState, useEffect, useCallback, useMemo } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import {
  AiMagicIcon,
  RefreshIcon,
  Alert02Icon,
  CheckmarkCircle01Icon,
  InformationCircleIcon,
  Shield01Icon,
} from '@hugeicons/core-free-icons';
import { renderMarkdown } from '../utils/markdown';
import { humanize, humanizeText } from '../utils/formatters';

const TONE_COLOR = {
  positive: 'var(--status-pass)',
  warning: 'var(--status-warning)',
  critical: 'var(--status-fail)',
  neutral: 'var(--text-secondary)',
};

const barColor = (v) => {
  const num = Number(v);
  if (num >= 80) return 'var(--status-pass)';
  if (num >= 55) return 'var(--status-warning)';
  return 'var(--status-fail)';
};

/**
 * AI-generated executive summary with deterministic presentation,
 * structured assessment overview, verified strengths, horizontal score bars
 * for areas needing improvement, and prioritized remediation actions.
 */
export default function AiSummary({ data, isRunning, apiBase = '', cachedSummary = null, onSummaryLoaded = null }) {
  const [state, setState] = useState('idle'); // idle | loading | ready | error | disabled
  const [summary, setSummary] = useState(null);
  const [message, setMessage] = useState('');

  const hasResults = !!(data && data.overall_score !== undefined);

  const fetchSummary = useCallback(async (refresh = false) => {
    setState('loading');
    try {
      const res = await fetch(`${apiBase}/api/summary${refresh ? '?refresh=1' : ''}`);
      const body = await res.json().catch(() => ({}));
      if (res.status === 503) {
        setState('disabled');
        setMessage(body.message || '');
        return;
      }
      if (!res.ok) {
        setState('error');
        setMessage(body.message || 'Failed to generate summary.');
        return;
      }
      setSummary(body);
      setState('ready');
      if (onSummaryLoaded) onSummaryLoaded(body);
    } catch {
      setState('error');
      setMessage('Cannot reach the server to generate the AI summary.');
    }
  }, [apiBase, onSummaryLoaded]);

  useEffect(() => {
    if (!hasResults || isRunning || cachedSummary) return;
    let cancelled = false;
    const id = setTimeout(() => {
      if (!cancelled) fetchSummary(false);
    }, 0);
    return () => {
      cancelled = true;
      clearTimeout(id);
    };
  }, [hasResults, isRunning, fetchSummary, cachedSummary]);

  const effectiveState = cachedSummary ? 'ready' : state;
  const effectiveSummary = cachedSummary || summary;

  // Fallback computation for areas needing improvement if omitted by API
  const computedImprovements = useMemo(() => {
    if (effectiveSummary?.areas_for_improvement && effectiveSummary.areas_for_improvement.length > 0) {
      return effectiveSummary.areas_for_improvement;
    }
    if (!data?.module_results) return [];

    const weak = [];
    Object.entries(data.module_results).forEach(([mid, r]) => {
      const score = Number(r.score) || 0;
      if (!r.passed || score < 80) {
        const anoms = r.anomalies || [];
        const recs = r.recommendations || [];
        const issue = anoms[0]?.message || r.summary || 'Scored below acceptable compliance threshold';
        const action = recs[0] || anoms[0]?.recommendation || 'Review findings and apply corrective measures';
        const severity = !r.passed || score < 50 ? 'HIGH' : 'MEDIUM';

        weak.push({
          module_name: r.module_name || mid,
          score: parseFloat(score.toFixed(1)),
          severity,
          issue,
          action,
        });
      }
    });

    return weak.sort((a, b) => a.score - b.score);
  }, [effectiveSummary, data]);

  if (!hasResults && !isRunning) return null;

  const badge = (
    <div className="ai-summary-badge">
      <HugeiconsIcon icon={AiMagicIcon} size={15} /> AI Executive Summary
    </div>
  );

  // Loading / running skeleton
  if (isRunning || effectiveState === 'loading' || effectiveState === 'idle') {
    return (
      <div className="executive-summary acrylic ai-summary">
        <div className="ai-summary-head">{badge}</div>
        <div className="skeleton skeleton-text" style={{ width: 320, height: 26, margin: '8px 0 18px' }} />
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit,minmax(130px,1fr))', gap: 12, marginBottom: 20 }}>
          {[0, 1, 2, 3].map(i => <div key={i} className="skeleton skeleton-box" style={{ height: 74 }} />)}
        </div>
        <div className="skeleton skeleton-text" />
        <div className="skeleton skeleton-text medium" />
        <div className="skeleton skeleton-text short" />
      </div>
    );
  }

  if (effectiveState === 'disabled' || effectiveState === 'error') {
    const disabled = effectiveState === 'disabled';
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
          <span>{message || (disabled ? 'AI summary is not configured.' : 'AI summary generation failed.')}</span>
        </div>
        {disabled && (
          <p className="ai-summary-hint">
            Add <code>GEMINI_API_KEY</code> to <code>ai-vnv/.env</code> and restart the server to enable the
            AI executive summary. Detailed evaluation metrics are available below regardless.
          </p>
        )}
      </div>
    );
  }

  // Ready State
  const s = effectiveSummary || {};
  const tone = TONE_COLOR[s.tone] || (data.overall_score >= 80 ? 'var(--status-pass)' : data.overall_score >= 60 ? 'var(--status-warning)' : 'var(--status-fail)');
  const verdictIcon = s.tone === 'positive' ? CheckmarkCircle01Icon : s.tone === 'critical' ? Alert02Icon : InformationCircleIcon;
  const highlights = Array.isArray(s.highlights) && s.highlights.length > 0 ? s.highlights : [
    { label: 'Overall V&V Score', value: `${(data.overall_score || 0).toFixed(1)}%`, tone: s.tone || 'positive' },
    { label: 'Modules Passed', value: `${data.modules_passed || 0} / ${data.total_modules || 17}`, tone: 'positive' },
    { label: 'Critical Anomalies', value: `${data.critical_anomalies || 0} Flagged`, tone: (data.critical_anomalies > 0 ? 'warning' : 'positive') },
    { label: 'Criticality & Rigor', value: `${data.criticality || 'CL2'} / ${data.rigor || 'AIVV_N'}`, tone: 'neutral' },
  ];

  const bulletBlock = (title, items, color, icon) =>
    Array.isArray(items) && items.length > 0 && (
      <div className="ai-bullets-card" style={{ borderColor: color }}>
        <div className="ai-bullets-title" style={{ color }}>
          {icon && <HugeiconsIcon icon={icon} size={15} />}
          <span>{title}</span>
        </div>
        <ul>
          {items.map((it, i) => (
            <li key={i}>{typeof it === 'string' ? humanizeText(it) : humanizeText(it.detail || it.text || JSON.stringify(it))}</li>
          ))}
        </ul>
      </div>
    );

  return (
    <div className="executive-summary acrylic ai-summary">
      <div className="ai-summary-head">
        {badge}
        <button className="btn btn-ghost btn-sm" onClick={() => fetchSummary(true)} title="Regenerate Executive Summary">
          <HugeiconsIcon icon={RefreshIcon} size={14} /> Regenerate
        </button>
      </div>

      {/* 1. Verdict Banner */}
      {(s.headline || s.verdict || data.readiness) && (
        <div className="ai-verdict" style={{ '--tone': tone }}>
          <div className="ai-verdict-icon" style={{ color: tone, background: `color-mix(in srgb, ${tone} 14%, transparent)` }}>
            <HugeiconsIcon icon={verdictIcon} size={22} />
          </div>
          <div className="ai-verdict-text">
            {s.headline ? (
              <div className="ai-verdict-headline">{humanizeText(s.headline)}</div>
            ) : (
              <div className="ai-verdict-headline">
                {data.system_name || 'AI System'} evaluation completed with {data.readiness ? humanize(data.readiness) : 'verification ready'}.
              </div>
            )}
            <div className="ai-verdict-meta">
              <span className="ai-verdict-chip" style={{ color: tone, borderColor: tone }}>
                {s.verdict ? humanize(s.verdict) : humanize(data.readiness || 'READY')}
              </span>
              <span className="ai-verdict-score-chip">
                Score: <strong>{(data.overall_score || 0).toFixed(1)}%</strong>
              </span>
            </div>
          </div>
        </div>
      )}

      {/* 2. Key Highlights / KPI Strip */}
      {highlights.length > 0 && (
        <div className="ai-highlights">
          {highlights.map((h, i) => (
            <div key={i} className="ai-highlight">
              <div className="ai-highlight-value" style={{ color: TONE_COLOR[h.tone] || 'var(--text-primary)' }}>
                {humanize(h.value)}
              </div>
              <div className="ai-highlight-label">{humanizeText(h.label)}</div>
            </div>
          ))}
        </div>
      )}

      {/* 3. Executive Assessment Narrative */}
      {s.narrative && (
        <div
          className="ai-narrative markdown-body"
          dangerouslySetInnerHTML={{ __html: renderMarkdown(humanizeText(s.narrative)) }}
        />
      )}

      {/* 4. Strengths & Concerns Grid */}
      {(Array.isArray(s.strengths) || Array.isArray(s.concerns)) && (
        <div className="ai-bullets-grid">
          {bulletBlock('Verified Strengths', s.strengths, 'var(--status-pass)', CheckmarkCircle01Icon)}
          {bulletBlock('Primary Operational Concerns', s.concerns, 'var(--status-warning)', Alert02Icon)}
        </div>
      )}

      {/* 5. Areas for Improvement (with Sleek Horizontal Score Bars) */}
      {computedImprovements.length > 0 && (
        <div className="ai-improvements-section">
          <div className="ai-section-header">
            <div className="ai-section-title">
              <HugeiconsIcon icon={Shield01Icon} size={16} style={{ color: 'var(--status-warning)' }} />
              <span>Prioritized Areas for Improvement</span>
            </div>
            <span className="ai-section-subtitle">
              {computedImprovements.length} {computedImprovements.length === 1 ? 'module requires' : 'modules require'} remediation prior to full deployment
            </span>
          </div>

          <div className="ai-improvements-grid">
            {computedImprovements.map((item, idx) => {
              const scoreNum = Number(item.score) || 0;
              const color = barColor(scoreNum);
              return (
                <div key={idx} className="ai-improvement-card">
                  <div className="ai-improvement-top">
                    <div className="ai-improvement-title-group">
                      <span className="ai-improvement-name">{humanizeText(item.module_name)}</span>
                      {item.severity && (
                        <span className={`ai-severity-badge severity-${item.severity.toLowerCase()}`}>
                          {item.severity}
                        </span>
                      )}
                    </div>
                    <div className="ai-improvement-score" style={{ color }}>
                      {scoreNum.toFixed(1)}%
                    </div>
                  </div>

                  {/* Sleek Horizontal Progress Bar matching module score style */}
                  <div className="ai-score-bar-track">
                    <div
                      className="ai-score-bar-fill"
                      style={{
                        width: `${Math.min(100, Math.max(2, scoreNum))}%`,
                        backgroundColor: color,
                      }}
                    />
                  </div>

                  {/* Identified Issue & Action Items */}
                  <div className="ai-improvement-details">
                    {item.issue && (
                      <div className="ai-detail-row">
                        <span className="ai-detail-tag tag-issue">Issue</span>
                        <span className="ai-detail-text">{humanizeText(item.issue)}</span>
                      </div>
                    )}
                    {item.action && (
                      <div className="ai-detail-row">
                        <span className="ai-detail-tag tag-action">Action</span>
                        <span className="ai-detail-text">{humanizeText(item.action)}</span>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* 6. Phased Next Steps & Remediation Roadmap */}
      {Array.isArray(s.next_steps) && s.next_steps.length > 0 && (
        <div className="ai-next-steps-card">
          <div className="ai-next-steps-header">
            <HugeiconsIcon icon={InformationCircleIcon} size={16} style={{ color: 'var(--accent)' }} />
            <span>Recommended Next Steps &amp; Action Plan</span>
          </div>
          <ol className="ai-next-steps-list">
            {s.next_steps.map((step, idx) => (
              <li key={idx}>
                <span className="ai-step-number">{idx + 1}</span>
                <span className="ai-step-text">{humanizeText(step)}</span>
              </li>
            ))}
          </ol>
        </div>
      )}
    </div>
  );
}
