import { OUTCOME_MAP, getModuleStatus } from '../data/moduleConfig';

/**
 * Summary tiles for the six final outcomes: Bias, Safety, Security, Robustness, Fairness, Reliability.
 * Each derives its status from the relevant module results.
 */
export default function SummaryTiles({ moduleResults, isRunning }) {
  if (!moduleResults && !isRunning) return null;

  const outcomes = Object.entries(OUTCOME_MAP).map(([label, moduleIds]) => {
    const scores = moduleIds
      .map(id => moduleResults?.[id])
      .filter(r => r && typeof r.score === 'number')
      .map(r => r.score);

    const avgScore = scores.length > 0
      ? scores.reduce((a, b) => a + b, 0) / scores.length
      : null;

    // Determine status from worst contributing module
    const statuses = moduleIds
      .map(id => moduleResults?.[id])
      .filter(Boolean)
      .map(r => getModuleStatus(r));

    let status = 'idle';
    if (statuses.includes('error') || statuses.includes('fail')) status = 'fail';
    else if (statuses.includes('warning')) status = 'warning';
    else if (statuses.includes('pass')) status = 'pass';

    // One-line takeaway
    let note = 'Not yet assessed';
    if (avgScore !== null) {
      if (status === 'fail' || status === 'error') note = 'Issues detected — review required';
      else if (status === 'warning') note = 'Marginal — monitor closely';
      else note = 'Within acceptable thresholds';
    }

    return { label, avgScore, status, note };
  });

  return (
    <div className="summary-tiles">
      {outcomes.map(({ label, avgScore, status, note }) => (
        <div key={label} className="summary-tile acrylic">
          <div className="summary-tile-label">{label}</div>
          {avgScore !== null ? (
            <div className="summary-tile-value" style={{ color: `var(--status-${status === 'error' ? 'fail' : status})` }}>
              {avgScore.toFixed(1)}%
            </div>
          ) : isRunning ? (
            <div className="skeleton skeleton-text" style={{ height: 36, width: 80, marginTop: 4, marginBottom: 8 }} />
          ) : (
            <div className="summary-tile-value">—</div>
          )}
          {avgScore === null && isRunning ? (
            <div className="skeleton skeleton-text short" style={{ height: 12, margin: 0 }} />
          ) : (
            <div className="summary-tile-note">{note}</div>
          )}
        </div>
      ))}
    </div>
  );
}
