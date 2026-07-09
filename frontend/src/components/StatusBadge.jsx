
/**
 * Shared status badge — flat pill, solid fill.
 * Used across sidebar, cards, summary tiles, detail views.
 *
 * @param {{ status: 'idle'|'running'|'pass'|'warning'|'fail'|'error', label?: string }} props
 */
const LABELS = {
  idle: 'Not Run',
  running: 'Running',
  pass: 'Passed',
  warning: 'Warning',
  fail: 'Failed',
  error: 'Error',
};

export default function StatusBadge({ status = 'idle', label }) {
  return (
    <span className={`status-badge ${status}`}>
      {label || LABELS[status] || status}
    </span>
  );
}
