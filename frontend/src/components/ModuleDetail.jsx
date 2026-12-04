import { useEffect } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import { Cancel01Icon, PlayIcon } from '@hugeicons/core-free-icons';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import StatusBadge from './StatusBadge';
import ModuleCharts from './ModuleCharts';
import ChartTooltip from './ChartTooltip';
import { getModuleStatus } from '../data/moduleConfig';

/* ── Chart styling constants ── */
const AX  = { fontSize: 11, fill: 'var(--text-secondary)', fontFamily: "'Inter', sans-serif" };
const AXM = { fontSize: 10, fill: 'var(--text-muted)', fontFamily: "'JetBrains Mono', monospace" };
const CC  = { PASS: '#3a9a6b', WARNING: '#c08b2d', FAIL: '#c44a4a' };

/**
 * Centered modal detail view for a module.
 * Shows: description, score bar, interactive recharts, anomalies, details, metrics, run info.
 */
export default function ModuleDetail({ module, result, onClose, metricsData, onRunModule, isRunning }) {
  // Close on ESC key
  useEffect(() => {
    if (!module) return;
    const handleKey = (e) => {
      if (e.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', handleKey);
    return () => document.removeEventListener('keydown', handleKey);
  }, [module, onClose]);

  if (!module) return null;
  const isPending = !result && isRunning;

  const status = getModuleStatus(result);
  const score = result?.score ?? null;
  const anomalies = result?.anomalies || [];
  const recommendations = result?.recommendations || [];
  const details = result?.details || {};
  const detailEntries = Object.entries(details).filter(([, v]) => v !== null && v !== undefined && v !== '');
  const execTime = result?.execution_time_seconds;
  const timestamp = result?.timestamp ? new Date(result.timestamp).toLocaleString() : null;
  const errorMsg = result?.error;
  const moduleName = result?.module_name || module.name;
  const readiness = result?.readiness;

  const isMetricsModule = module.id === 'metrics';
  const metricsChartData = isMetricsModule && metricsData?.metrics
    ? metricsData.metrics.map(m => ({
        name: m.name.length > 22 ? m.name.substring(0, 20) + '…' : m.name,
        fullName: m.name,
        value: typeof m.value === 'number' ? parseFloat(m.value.toFixed(1)) : 0,
        target: m.target, status: m.status, unit: m.unit,
      }))
    : null;

  return (
    <>
      <div className="detail-scrim" onClick={onClose} />
      <div className="detail-panel acrylic" role="dialog" aria-label={`${module.name} details`}>
        {/* Header */}
        <div className="detail-header">
          <div className="detail-header-info">
            <span className="detail-category">Module {module.number} · {module.category}</span>
            <h2 className="detail-name">{moduleName}</h2>
            <div style={{ display: 'flex', gap: '8px', alignItems: 'center', marginTop: '2px' }}>
              <StatusBadge status={status} />
              {readiness && readiness !== 'ERROR' && (
                <span className="mono" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                  {readiness.replace(/_/g, ' ')}
                </span>
              )}
            </div>
          </div>
          <button className="btn-icon" onClick={onClose} aria-label="Close" id="detail-close-btn">
            <HugeiconsIcon icon={Cancel01Icon} size={20} />
          </button>
        </div>

        <div className="detail-scroll">
          <div className="detail-body">
            {/* Description */}
            <div className="detail-section">
              <div className="detail-section-title">Description</div>
              <p className="detail-description">{module.description}</p>
            </div>

            {isPending ? (
              <div className="detail-section">
                <div className="skeleton skeleton-box" style={{ height: 60, marginBottom: 16 }} />
                <div className="skeleton skeleton-box" style={{ height: 200, marginBottom: 16 }} />
                <div className="skeleton skeleton-text" />
                <div className="skeleton skeleton-text medium" />
                <div className="skeleton skeleton-text short" />
              </div>
            ) : (
              <>
                {/* Score with visual bar */}
            {score !== null && (
              <div className="detail-section">
                <div className="detail-section-title">Score</div>
                <div style={{ display: 'flex', alignItems: 'baseline', gap: '10px' }}>
                  <div className="detail-score" style={{ color: `var(--status-${status === 'error' ? 'fail' : status})` }}>
                    {score.toFixed(1)}%
                  </div>
                  <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>/ 100</span>
                </div>
                <div style={{
                  width: '100%', height: '5px', borderRadius: '3px',
                  background: 'var(--border-subtle)', marginTop: '6px', overflow: 'hidden'
                }}>
                  <div style={{
                    width: `${Math.max(0, Math.min(100, score))}%`, height: '100%', borderRadius: '3px',
                    background: `var(--status-${status === 'error' ? 'fail' : status})`,
                    transition: 'width 0.5s ease'
                  }} />
                </div>
              </div>
            )}

            {/* Interactive recharts for this module */}
            <ModuleCharts moduleId={module.id} result={result} metricsData={metricsData} />

            {/* Error */}
            {errorMsg && (
              <div className="detail-section">
                <div className="detail-section-title">Error</div>
                <div className="anomaly-item">
                  <div className="anomaly-severity">Error</div>
                  <div className="anomaly-message mono" style={{ fontSize: '12px', wordBreak: 'break-all' }}>{errorMsg}</div>
                </div>
              </div>
            )}

            {/* Anomalies */}
            {anomalies.length > 0 && (
              <div className="detail-section">
                <div className="detail-section-title">Anomalies ({anomalies.length})</div>
                <ul className="anomaly-list">
                  {anomalies.map((a, i) => (
                    <li key={i} className="anomaly-item">
                      <div className="anomaly-severity">{a.severity}</div>
                      <div className="anomaly-message">{a.message}</div>
                      {a.recommendation && <div className="anomaly-recommendation">↳ {a.recommendation}</div>}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {/* Details key-value */}
            {detailEntries.length > 0 && (
              <div className="detail-section">
                <div className="detail-section-title">Output Details</div>
                <div className="detail-kv-list">
                  {detailEntries.map(([key, value]) => (
                    <div key={key} className="detail-kv-row">
                      <span className="detail-kv-key">{key.replace(/_/g, ' ')}</span>
                      <span className="detail-kv-value">
                        {typeof value === 'number' ? value.toFixed(2) : String(value)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Recommendations */}
            {recommendations.length > 0 && (
              <div className="detail-section">
                <div className="detail-section-title">Recommendations</div>
                <ul style={{ paddingLeft: '16px', display: 'flex', flexDirection: 'column', gap: '4px' }}>
                  {recommendations.map((r, i) => (
                    <li key={i} style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>{r}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* Metrics: interactive value-vs-target chart */}
            {metricsChartData && (
              <div className="detail-section">
                <div className="detail-section-title">Metrics — Value vs Target</div>
                <div style={{ width: '100%', height: metricsChartData.length * 26 + 40 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={metricsChartData} layout="vertical"
                      margin={{ left: 4, right: 16, top: 6, bottom: 4 }} barGap={2} barCategoryGap="14%">
                      <XAxis type="number" domain={[0, 110]} tick={AXM}
                        axisLine={{ stroke: 'var(--chart-grid)' }} tickLine={false} />
                      <YAxis type="category" dataKey="name" width={130} tick={AX}
                        axisLine={false} tickLine={false} />
                      <Tooltip content={<ChartTooltip />} cursor={{ fill: 'var(--chart-cursor)' }} />
                      <Bar dataKey="value" name="value" radius={[0, 3, 3, 0]} maxBarSize={11}>
                        {metricsChartData.map((e, i) => <Cell key={i} fill={CC[e.status] || CC.WARNING} />)}
                      </Bar>
                      <Bar dataKey="target" name="target" radius={[0, 3, 3, 0]} maxBarSize={11} fill="var(--chart-grid)" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {/* Metrics quality summary */}
            {isMetricsModule && metricsData?.summary && (
              <div className="detail-section">
                <div className="detail-section-title">Quality Summary</div>
                <div className="detail-kv-list">
                  <div className="detail-kv-row"><span className="detail-kv-key">Total Metrics</span><span className="detail-kv-value">{metricsData.summary.total_metrics}</span></div>
                  <div className="detail-kv-row"><span className="detail-kv-key">Passed</span><span className="detail-kv-value" style={{ color: 'var(--status-pass)' }}>{metricsData.summary.passed}</span></div>
                  <div className="detail-kv-row"><span className="detail-kv-key">Warnings</span><span className="detail-kv-value" style={{ color: 'var(--status-warning)' }}>{metricsData.summary.warning}</span></div>
                  <div className="detail-kv-row"><span className="detail-kv-key">Failed</span><span className="detail-kv-value" style={{ color: 'var(--status-fail)' }}>{metricsData.summary.failed}</span></div>
                  <div className="detail-kv-row"><span className="detail-kv-key">Overall Quality</span><span className="detail-kv-value">{metricsData.overall_quality_score?.toFixed(1)}%</span></div>
                </div>
              </div>
            )}

            {/* Metrics category breakdown */}
            {isMetricsModule && metricsData?.summary?.by_category && (
              <div className="detail-section">
                <div className="detail-section-title">Category Breakdown</div>
                <div className="detail-kv-list">
                  {Object.entries(metricsData.summary.by_category).map(([cat, info]) => (
                    <div key={cat} className="detail-kv-row">
                      <span className="detail-kv-key">{cat}</span>
                      <span className="detail-kv-value">{info.passed}/{info.total} passed · avg {info.avg_value?.toFixed(1)}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
            </>
            )}

            {/* Run metadata */}
            {!isPending && (
              <div className="detail-section">
                <div className="detail-section-title">Run Info</div>
              <div className="detail-meta-row">
                {timestamp && <div className="detail-meta"><span className="detail-meta-label">Last Run</span><span className="detail-meta-value">{timestamp}</span></div>}
                {execTime != null && <div className="detail-meta"><span className="detail-meta-label">Duration</span><span className="detail-meta-value">{execTime.toFixed(2)}s</span></div>}
                {result?.passed !== undefined && <div className="detail-meta"><span className="detail-meta-label">Passed</span><span className="detail-meta-value">{result.passed ? 'Yes' : 'No'}</span></div>}
              </div>
              </div>
            )}

            {/* Run controls */}
            <div className="detail-section">
              <button
                className="btn btn-ghost btn-sm"
                id={`run-${module.id}-btn`}
                onClick={() => onRunModule?.(module.id)}
                disabled={isRunning}
              >
                <HugeiconsIcon icon={PlayIcon} size={14} />
                {isRunning ? 'Running…' : 'Run This Module'}
              </button>
            </div>
          </div>
        </div>
      </div>
    </>
  );
}
