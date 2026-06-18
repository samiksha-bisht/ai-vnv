import React, { useState, useEffect } from 'react';
import { Activity, AlertTriangle, CheckCircle, ShieldAlert, Cpu, Database, ActivitySquare, Server, LayoutDashboard } from 'lucide-react';
import './index.css';

function App() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    // Fetch the executive summary JSON
    fetch('/data.json')
      .then((res) => res.json())
      .then((json) => {
        setData(json);
        setLoading(false);
      })
      .catch((err) => {
        console.error("Failed to load data:", err);
        setLoading(false);
      });
  }, []);

  if (loading) {
    return (
      <div className="loading-state">
        <Activity size={48} />
        <h2>Initializing V&V Interface...</h2>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="dashboard-container">
        <div className="glass-panel" style={{ textAlign: 'center', borderColor: 'var(--status-fail)' }}>
          <AlertTriangle size={48} color="var(--status-fail)" style={{ marginBottom: '16px' }} />
          <h2>Failed to load V&V data</h2>
          <p className="subtitle">Could not find data.json in the public directory.</p>
        </div>
      </div>
    );
  }

  const { overall_score, readiness, total_time_seconds, modules_passed, modules_failed, module_results, modules_errored } = data;
  
  // Extract all anomalies from modules
  const allAnomalies = Object.values(module_results)
    .flatMap(mod => mod.anomalies || [])
    .filter(a => a); // Ensure no nulls

  // Format the score
  const isNeedsImprovement = readiness === 'NEEDS_IMPROVEMENT';

  return (
    <div className="dashboard-container">
      <header style={{ display: 'flex', alignItems: 'center', gap: '16px', marginBottom: '40px' }}>
        <ShieldAlert size={40} color="var(--accent-cyan)" />
        <div>
          <h1 className="title">DRDO V&V Agent</h1>
          <p className="subtitle" style={{ margin: 0 }}>Automated AI Verification & Validation Dashboard</p>
        </div>
      </header>

      {/* Hero Section */}
      <div className="grid-hero">
        <div className="glass-panel score-card">
          <h3 style={{ color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.1em', fontSize: '0.9rem' }}>Overall Readiness</h3>
          <div className={`score-value ${isNeedsImprovement ? 'needs_improvement' : 'ready'}`}>
            {overall_score.toFixed(1)}%
          </div>
          <span className={`badge ${isNeedsImprovement ? 'warn' : 'pass'}`}>
            {readiness.replace(/_/g, ' ')}
          </span>
        </div>

        <div className="glass-panel" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
          <h3 style={{ marginBottom: '24px' }}>Execution Summary</h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '8px' }}>
                <CheckCircle size={18} color="var(--status-pass)" /> Modules Passed
              </span>
              <strong>{modules_passed}</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '8px' }}>
                <AlertTriangle size={18} color="var(--status-fail)" /> Modules Failed/Error
              </span>
              <strong>{modules_failed + (modules_errored || 0)}</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '8px' }}>
                <ActivitySquare size={18} color="var(--accent-cyan)" /> Total Time
              </span>
              <strong>{total_time_seconds.toFixed(1)}s</strong>
            </div>
          </div>
        </div>
      </div>

      {/* Critical Anomalies Section */}
      {allAnomalies && allAnomalies.length > 0 && (
        <div className="glass-panel" style={{ marginBottom: '40px', borderColor: 'rgba(255, 51, 102, 0.3)' }}>
          <h2 style={{ marginBottom: '24px', display: 'flex', alignItems: 'center', gap: '12px' }}>
            <AlertTriangle color="var(--status-fail)" />
            Critical Anomalies Detected
          </h2>
          <ul className="anomaly-list">
            {allAnomalies.map((anomaly, index) => (
              <li key={index} className="anomaly-item">
                <AlertTriangle className="anomaly-icon" size={20} />
                <div>
                  <strong style={{ display: 'block', color: 'var(--text-main)', marginBottom: '4px' }}>[{anomaly.severity}] {anomaly.message || 'Issue Detected'}</strong>
                  <span style={{ color: 'var(--text-muted)' }}>{anomaly.recommendation || anomaly.description || 'No description provided.'}</span>
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Modules Grid */}
      <h2 style={{ marginBottom: '24px', display: 'flex', alignItems: 'center', gap: '12px' }}>
        <LayoutDashboard color="var(--accent-cyan)" />
        Module Validation Details
      </h2>
      
      <div className="grid-modules">
        {Object.entries(module_results).map(([name, details]) => {
          let statusClass = details.status === 'PASS' ? 'pass' : (details.status === 'ERROR' ? 'error' : 'fail');
          if (details.status === 'WARNING') statusClass = 'warn';

          return (
            <div key={name} className="glass-panel module-card">
              <div className="module-header">
                <span className="module-name">{name}</span>
                <span className={`badge ${statusClass}`}>{details.status}</span>
              </div>
              <div className="module-score" style={{ marginTop: '8px' }}>
                {details.score.toFixed(1)}%
              </div>
              <div className="progress-bg">
                <div 
                  className={`progress-fill ${statusClass}`} 
                  style={{ width: `${Math.max(0, details.score)}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default App;
