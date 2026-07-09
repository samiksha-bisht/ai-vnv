
/**
 * Pipeline status strip — shows overall state and counts.
 */
export default function PipelineStatus({ data, isRunning }) {
  if (!data || typeof data.overall_score !== 'number') {
    return (
      <div className="pipeline-strip">
        <div className="pipeline-state">
          <span className="pipeline-state-dot" style={{ background: isRunning ? 'var(--status-running)' : 'var(--status-idle)' }} />
          <span>{isRunning ? 'Pipeline is running...' : 'Idle — no pipeline run loaded'}</span>
        </div>
        {isRunning && (
          <div className="pipeline-stats" style={{ display: 'flex', gap: 16 }}>
            <div className="skeleton skeleton-text" style={{ width: 80, height: 16, margin: 0 }} />
            <div className="skeleton skeleton-text" style={{ width: 60, height: 16, margin: 0 }} />
          </div>
        )}
      </div>
    );
  }

  const { overall_score, readiness, modules_passed, modules_failed, modules_errored, total_time_seconds } = data;
  const totalModules = modules_passed + modules_failed + (modules_errored || 0);
  const hasFail = modules_failed > 0 || (modules_errored || 0) > 0;
  const dotColor = hasFail ? 'var(--status-warning)' : 'var(--status-pass)';
  const stateLabel = readiness === 'NEEDS_IMPROVEMENT'
    ? 'Completed — needs improvement'
    : readiness === 'READY'
      ? 'Completed — ready'
      : `Completed — ${readiness.toLowerCase().replace(/_/g, ' ')}`;

  return (
    <div className="pipeline-strip">
      <div className="pipeline-state">
        <span className="pipeline-state-dot" style={{ background: dotColor }} />
        <span>{stateLabel}</span>
      </div>
      <div className="pipeline-stats">
        <span className="pipeline-stat">{modules_passed}/{totalModules} passed</span>
        <span className="pipeline-stat">Score: {overall_score.toFixed(1)}%</span>
        <span className="pipeline-stat">{total_time_seconds.toFixed(1)}s</span>
      </div>
    </div>
  );
}
