import StatusBadge from './StatusBadge';
import { getModuleStatus } from '../data/moduleConfig';

/**
 * Module card — clickable acrylic card in the dashboard grid.
 */
export default function ModuleCard({ module, result, onClick, isRunning }) {
  const status = isRunning ? 'running' : getModuleStatus(result);
  const score = result?.score ?? null;
  const summary = result?.summary || module.description;
  const timestamp = result?.timestamp
    ? new Date(result.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    : null;

  return (
    <div
      className={`module-card acrylic ${isRunning ? 'card-running' : ''}`}
      onClick={onClick}
      role="button"
      tabIndex={0}
      onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') onClick(); }}
      id={`card-${module.id}`}
    >
      <div className="module-card-header">
        <div>
          <div className="module-card-number">Module {module.number}</div>
          <div className="module-card-name">{module.name}</div>
        </div>
        <StatusBadge status={status} />
      </div>

      {result ? (
        <div className="module-card-summary">{summary}</div>
      ) : isRunning ? (
        <div className="module-card-summary">
          <div className="skeleton skeleton-text" />
          <div className="skeleton skeleton-text medium" />
        </div>
      ) : (
        <div className="module-card-summary">{summary}</div>
      )}

      <div className="module-card-footer">
        {timestamp && <span className="module-card-time">{timestamp}</span>}
        {score !== null ? (
          <span
            className="module-card-score"
            style={{ color: `var(--status-${status === 'error' ? 'fail' : status})` }}
          >
            {score.toFixed(1)}%
          </span>
        ) : isRunning ? (
          <div className="skeleton skeleton-text" style={{ width: 40, height: 20, margin: 0 }} />
        ) : null}
      </div>
    </div>
  );
}
