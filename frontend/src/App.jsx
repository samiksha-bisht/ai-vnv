import { useState, useEffect, useRef, useCallback } from "react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import { HugeiconsIcon } from '@hugeicons/react';
import { SidebarLeftIcon } from '@hugeicons/core-free-icons';
import { MODULES, getModuleStatus } from './data/moduleConfig';
import Sidebar from './components/Sidebar';
import PipelineStatus from './components/PipelineStatus';
import SummaryTiles from './components/SummaryTiles';
import ModuleCard from './components/ModuleCard';
import ModuleDetail from './components/ModuleDetail';
import UploadView from './components/UploadView';
import AiSummary from './components/AiSummary';
import ReportDownload from './components/ReportDownload';
import ChartTooltip from './components/ChartTooltip';
import { Toaster, toast } from 'sonner';
import { getUpload, deleteUpload as deleteUploadFromDB } from './utils/clientStorage';

const API_BASE = '';

export default function App() {
  const [data, setData] = useState(null);
  const [metricsData, setMetricsData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [theme, setTheme] = useState('dark');
  
  // Sidebar is now permanently open
  const [activeModuleId, setActiveModuleId] = useState(null);

  // Pipeline run state
  const [pipelineStatus, setPipelineStatus] = useState('idle'); // idle | running | completed | error
  const [runningModuleId, setRunningModuleId] = useState(null);
  const [progress, setProgress] = useState({ current: 0, total: 0, moduleName: '' });
  
  // Upload state
  const [showUpload, setShowUpload] = useState(true);
  const [isUploading, setIsUploading] = useState(false);

  // Per-run AI summary cache — so switching history items shows the right summary
  const [cachedSummary, setCachedSummary] = useState(null);

  // Responsive mobile sidebar state
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const eventSourceRef = useRef(null);
  const toastIdRef = useRef(null);
  const toastTimeoutRef = useRef(null);
  const lastToastTextRef = useRef('');

  // Time with no progress before a loading toast is considered "stuck" and gains
  // a manual Dismiss button so it can never be trapped on screen forever.
  const STUCK_THRESHOLD_MS = 60000;

  const clearToastDismissTimer = useCallback(() => {
    if (toastTimeoutRef.current) {
      clearTimeout(toastTimeoutRef.current);
      toastTimeoutRef.current = null;
    }
  }, []);

  // (Re)arm the stuck-timer. Called on every progress event so the Dismiss
  // button only appears if progress genuinely stalls at one place.
  const armToastDismissTimer = useCallback(() => {
    clearToastDismissTimer();
    toastTimeoutRef.current = setTimeout(() => {
      if (toastIdRef.current) {
        const base = lastToastTextRef.current || 'Still working…';
        toast.loading(`${base} — taking longer than expected`, {
          id: toastIdRef.current,
          duration: Infinity,
          action: {
            label: 'Dismiss',
            onClick: () => {
              toast.dismiss(toastIdRef.current);
              toastIdRef.current = null;
              clearToastDismissTimer();
            },
          },
        });
      }
    }, STUCK_THRESHOLD_MS);
  }, [clearToastDismissTimer]);

  // Show or update the active loading toast and re-arm the stuck-timer.
  const showLoadingToast = useCallback((text) => {
    lastToastTextRef.current = text;
    if (toastIdRef.current) {
      toast.loading(text, { id: toastIdRef.current });
    } else {
      toastIdRef.current = toast.loading(text);
    }
    armToastDismissTimer();
  }, [armToastDismissTimer]);

  // History & current system tracking
  const [currentSystemName, setCurrentSystemName] = useState('AI System');
  const [uploadHistory, setUploadHistory] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem('vnv_history')) || [];
    } catch { return []; }
  });

  const addHistory = useCallback((name) => {
    setUploadHistory(prev => {
      const updated = [{ name, date: new Date().toLocaleDateString() }, ...prev.filter(h => h.name !== name)].slice(0, 10);
      localStorage.setItem('vnv_history', JSON.stringify(updated));
      return updated;
    });
  }, []);

  // ─── Load data ──────────────────────────────────────────────────────
  const loadData = useCallback(() => {
    // Try API first, fall back to static files
    Promise.all([
      fetch(`${API_BASE}/api/data`).then(r => r.ok ? r.json() : null).catch(() => null),
      fetch(`${API_BASE}/api/metrics`).then(r => r.ok ? r.json() : null).catch(() => null),
    ]).then(([apiData, apiMetrics]) => {
      if (apiData) {
        setData(apiData);
        setMetricsData(apiMetrics);
        setLoading(false);
      } else {
        // Fallback to static files if API is not running
        Promise.all([
          fetch('/data.json').then(r => r.json()).catch(() => null),
          fetch('/metrics.json').then(r => r.json()).catch(() => null),
        ]).then(() => {
          // Always start on upload view for new assessments
          setShowUpload(true);
          setLoading(false);
        });
      }
    });
  }, []);

  useEffect(() => { loadData(); }, [loadData]);

  // ─── Attach data + summary to history ───────────────────────────────
  useEffect(() => {
    // If we have fully loaded data and it's not currently running
    if (data && metricsData && pipelineStatus !== 'running') {
      const sysName = data.system_name || currentSystemName;
      setUploadHistory(prev => {
        const existingIdx = prev.findIndex(h => h.name === sysName);
        if (existingIdx !== -1 && !prev[existingIdx].data) {
          const updated = [...prev];
          updated[existingIdx] = {
            ...updated[existingIdx],
            data,
            metricsData,
            aiSummary: cachedSummary || updated[existingIdx].aiSummary || null,
          };
          localStorage.setItem('vnv_history', JSON.stringify(updated));
          return updated;
        }
        return prev;
      });
    }
  }, [data, metricsData, pipelineStatus, currentSystemName, cachedSummary]);

  // When a fresh AI summary is generated, cache it and attach to the history entry
  const handleSummaryLoaded = useCallback((summaryData) => {
    setCachedSummary(summaryData);
    const sysName = currentSystemName;
    setUploadHistory(prev => {
      const idx = prev.findIndex(h => h.name === sysName);
      if (idx !== -1) {
        const updated = [...prev];
        updated[idx] = { ...updated[idx], aiSummary: summaryData };
        localStorage.setItem('vnv_history', JSON.stringify(updated));
        return updated;
      }
      return prev;
    });
  }, [currentSystemName]);

  const handleLoadHistoryItem = useCallback((historyItem) => {
    if (historyItem.data && historyItem.metricsData) {
      setData(historyItem.data);
      setMetricsData(historyItem.metricsData);
      setCurrentSystemName(historyItem.name);
      setCachedSummary(historyItem.aiSummary || null);
      setShowUpload(false);
      setPipelineStatus('idle');
    } else {
      toast.error('Results for this system are still processing or unavailable.');
    }
  }, []);

  const handleDeleteHistoryItem = useCallback((name) => {
    setUploadHistory(prev => {
      const updated = prev.filter(h => h.name !== name);
      localStorage.setItem('vnv_history', JSON.stringify(updated));
      return updated;
    });
    // Also remove cached files from IndexedDB
    deleteUploadFromDB(name).catch(() => {});
  }, []);

  // ─── SSE connection for live progress ───────────────────────────────
  const connectSSE = useCallback(() => {
    if (eventSourceRef.current) {
      eventSourceRef.current.close();
    }

    try {
      const es = new EventSource(`${API_BASE}/api/events`);
      eventSourceRef.current = es;

      es.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);

          switch (msg.type) {
            case 'connected':
              if (msg.status === 'running') {
                setPipelineStatus('running');
              }
              break;

            case 'module_start': {
              const modName = msg.module_name || msg.module_id;
              setRunningModuleId(msg.module_id);
              setProgress({ current: msg.index, total: msg.total, moduleName: modName });
              showLoadingToast(`Running ${modName} (${msg.index}/${msg.total})...`);
              break;
            }

            case 'module_complete':
              // Live-update the data with this module's result
              setData(prev => {
                return {
                  ...(prev || {}),
                  module_results: {
                    ...(prev?.module_results || {}),
                    [msg.module_id]: msg.result,
                  },
                };
              });
              break;

            case 'pipeline_complete':
              setPipelineStatus('completed');
              setRunningModuleId(null);
              setProgress({ current: 0, total: 0, moduleName: '' });
              clearToastDismissTimer();
              if (toastIdRef.current) {
                toast.success('Pipeline completed successfully', { id: toastIdRef.current });
                toastIdRef.current = null;
              }
              // Reload full data
              setTimeout(() => loadData(), 500);
              break;

            case 'pipeline_error':
              setPipelineStatus('error');
              clearToastDismissTimer();
              if (toastIdRef.current) {
                toast.error(msg.error, { id: toastIdRef.current });
                toastIdRef.current = null;
              } else {
                toast.error(msg.error);
              }
              setRunningModuleId(null);
              break;

            default:
              break;
          }
        } catch {
          // Ignore parse errors from keepalive comments
        }
      };

      es.onerror = () => {
        // Transient disconnects auto-reconnect; only surface if the pipeline
        // isn't actively running so a live progress toast isn't killed early.
        // The stuck-timer remains the safety net for a genuinely trapped toast.
      };
    } catch {
      // SSE not available (API server not running) — that's fine
    }
  }, [loadData, showLoadingToast, clearToastDismissTimer]);

  useEffect(() => {
    connectSSE();
    return () => {
      if (eventSourceRef.current) eventSourceRef.current.close();
    };
  }, [connectSSE]);

  // ─── Run pipeline ───────────────────────────────────────────────────
  const runPipeline = useCallback(async (moduleId = null) => {
    setPipelineStatus('running');
    setRunningModuleId(moduleId);

    try {
      const res = await fetch(`${API_BASE}/api/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ module_id: moduleId }),
      });

      if (!res.ok) {
        const err = await res.json();
        setPipelineStatus('error');
        if (toastIdRef.current) {
          toast.error(err.error || 'Failed to start pipeline', { id: toastIdRef.current });
          toastIdRef.current = null;
        } else {
          toast.error(err.error || 'Failed to start pipeline');
        }
        setRunningModuleId(null);
      } else {
        showLoadingToast(moduleId ? 'Starting module run...' : 'Pipeline starting...');
      }
      // Progress will come via SSE
    } catch {
      setPipelineStatus('error');
      toast.error('Cannot connect to API server. Make sure api_server.py is running on port 5000.');
      setRunningModuleId(null);
    }
  }, [showLoadingToast]);

  // ─── Handle Upload ──────────────────────────────────────────────────
  const handleUpload = async (formData) => {
    setIsUploading(true);
    try {
      const res = await fetch(`${API_BASE}/api/upload`, {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) {
        const err = await res.json();
        toast.error(err.error || 'Upload failed');
      } else {
        // Upload successful, pipeline started
        const sysName = formData.get('system_name') || 'AI System';
        setCurrentSystemName(sysName);
        addHistory(sysName);

        setData(null);
        setMetricsData(null);
        setCachedSummary(null);
        setProgress({ current: 0, total: 0, moduleName: '' });
        setShowUpload(false);
        setPipelineStatus('running');
        showLoadingToast('Upload successful, pipeline starting...');
      }
    } catch {
      toast.error('Cannot connect to backend server. Make sure api_server.py is running.');
    } finally {
      setIsUploading(false);
    }
  };

  // Re-run pipeline using cached files from IndexedDB
  const handleRerunFromCache = useCallback(async (systemName) => {
    try {
      const cached = await getUpload(systemName);
      if (!cached || !cached.modelFile) {
        toast.error('Cached files not found. Please upload again.');
        return;
      }

      setIsUploading(true);
      const formData = new FormData();
      formData.append('model_file', cached.modelFile);
      if (cached.datasetFile) {
        formData.append('dataset_file', cached.datasetFile);
      }
      formData.append('system_name', cached.config?.system_name || systemName);
      formData.append('application_domain', cached.config?.application_domain || 'general');
      formData.append('target_column', cached.config?.target_column || '');

      const res = await fetch(`${API_BASE}/api/upload`, {
        method: 'POST',
        body: formData,
      });

      if (!res.ok) {
        const err = await res.json();
        toast.error(err.error || 'Re-run failed');
      } else {
        setCurrentSystemName(systemName);
        addHistory(systemName);
        setData(null);
        setMetricsData(null);
        setCachedSummary(null);
        setProgress({ current: 0, total: 0, moduleName: '' });
        setShowUpload(false);
        setPipelineStatus('running');
        showLoadingToast('Re-running pipeline from cached files...');
      }
    } catch {
      toast.error('Cannot connect to backend server.');
    } finally {
      setIsUploading(false);
    }
  }, [addHistory, showLoadingToast]);

  const handleRunDemo = async () => {
    setIsUploading(true);
    try {
      const res = await fetch(`${API_BASE}/api/run_demo`, {
        method: 'POST',
      });
      if (!res.ok) {
        const err = await res.json();
        toast.error(err.error || 'Failed to start demo pipeline');
      } else {
        setCurrentSystemName('Indian Airlines Flight Delay & Congestion Predictor');
        addHistory('Indian Airlines Flight Delay & Congestion Predictor');

        setData(null);
        setMetricsData(null);
        setCachedSummary(null);
        setProgress({ current: 0, total: 0, moduleName: '' });
        setShowUpload(false);
        setPipelineStatus('running');
        showLoadingToast('Demo pipeline starting...');
      }
    } catch {
      toast.error('Cannot connect to backend server. Make sure api_server.py is running.');
    } finally {
      setIsUploading(false);
    }
  };

  const handleRunDemo2 = async () => {
    setIsUploading(true);
    try {
      const res = await fetch(`${API_BASE}/api/run_demo2`, {
        method: 'POST',
      });
      if (!res.ok) {
        const err = await res.json();
        toast.error(err.error || 'Failed to start demo pipeline');
      } else {
        setCurrentSystemName('Loan Approval System');
        addHistory('Loan Approval System');

        setData(null);
        setMetricsData(null);
        setCachedSummary(null);
        setProgress({ current: 0, total: 0, moduleName: '' });
        setShowUpload(false);
        setPipelineStatus('running');
        showLoadingToast('Demo pipeline starting...');
      }
    } catch {
      toast.error('Cannot connect to backend server. Make sure api_server.py is running.');
    } finally {
      setIsUploading(false);
    }
  };

  // ─── Theme toggle ──────────────────────────────────────────────────
  const toggleTheme = () => {
    const next = theme === 'dark' ? 'light' : 'dark';
    setTheme(next);
    document.documentElement.setAttribute('data-theme', next);
  };

  // ─── Module selection ──────────────────────────────────────────────
  const openModule = (id) => setActiveModuleId(id);
  const closeModule = () => setActiveModuleId(null);

  const activeModule = MODULES.find(m => m.id === activeModuleId) || null;
  const activeResult = data?.module_results?.[activeModuleId] || null;

  // ─── Phase scores for chart ────────────────────────────────────────
  const phaseChartData = data?.phase_scores
    ? Object.entries(data.phase_scores).map(([name, score]) => ({
        name,
        score: parseFloat(score.toFixed(1)),
      }))
    : [];

  const phaseBarColor = (score) => {
    if (score >= 80) return 'var(--status-pass)';
    if (score >= 55) return 'var(--status-warning)';
    return 'var(--status-fail)';
  };

  const isRunning = pipelineStatus === 'running';

  // ─── Loading state ─────────────────────────────────────────────────
  if (loading) {
    return (
      <div style={{
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        height: '100vh', color: 'var(--text-muted)',
        fontFamily: "'Outfit', sans-serif", fontSize: '14px'
      }}>
        Loading pipeline data…
      </div>
    );
  }
  return (
    <div className={`app-layout ${mobileSidebarOpen ? 'sidebar-open' : ''}`}>
      <Toaster 
        position="top-center" 
        visibleToasts={4}
        toastOptions={{
          style: {
            background: 'var(--bg-solid)',
            color: 'var(--text-primary)',
            border: '1px solid var(--border-subtle)',
            boxShadow: 'none',
            borderRadius: 'var(--radius-lg)',
            fontFamily: "'Inter', sans-serif",
            padding: '12px 16px'
          }
        }}
      />

      {/* Floating Toggle Button for Mobile */}
      <button 
        className="mobile-sidebar-toggle"
        onClick={() => setMobileSidebarOpen(prev => !prev)}
        aria-label="Toggle navigation menu"
      >
        <HugeiconsIcon icon={SidebarLeftIcon} size={20} />
      </button>

      {/* Backdrop Scrim for Mobile */}
      <div 
        className={`sidebar-scrim-mobile ${mobileSidebarOpen ? 'active' : ''}`}
        onClick={() => setMobileSidebarOpen(false)}
      />

      <Sidebar
        moduleResults={data?.module_results}
        activeModuleId={activeModuleId}
        onSelectModule={openModule}
        onNewAssessment={() => setShowUpload(true)}
        theme={theme}
        onToggleTheme={toggleTheme}
        onRunPipeline={() => runPipeline()}
        isRunning={isRunning}
        isUploadView={showUpload}
        uploadHistory={uploadHistory}
        onLoadHistoryItem={handleLoadHistoryItem}
        onDeleteHistoryItem={handleDeleteHistoryItem}
        onRerunFromCache={handleRerunFromCache}
        openMobile={mobileSidebarOpen}
        onCloseMobile={() => setMobileSidebarOpen(false)}
      />

      <div className={`main-area`}>


        {/* Error banner removed */}

        {showUpload ? (
          <UploadView
            onUploadComplete={handleUpload}
            onRunDemo={handleRunDemo}
            onRunDemo2={handleRunDemo2}
            isUploading={isUploading}
            lastSystemName={currentSystemName}
          />
        ) : (
          <div className="main-content">
            <div className="system-name-container">
              <h1 className="system-name-header">
                {data?.system_name || currentSystemName}
              </h1>
            </div>
            <AiSummary data={data} isRunning={isRunning} apiBase={API_BASE}
              cachedSummary={cachedSummary} onSummaryLoaded={handleSummaryLoaded} />
            {data && data.overall_score !== undefined && !isRunning && (
              <ReportDownload apiBase={API_BASE} data={data} />
            )}
            <PipelineStatus data={data} isRunning={isRunning} />
            <SummaryTiles moduleResults={data?.module_results} isRunning={isRunning} />

            {/* Phase breakdown + module scores side by side */}
            <div className="overview-row">
              {(phaseChartData.length > 0 || isRunning) && (
                <div className="overview-chart">
                  <h2 className="section-header">Phase Breakdown</h2>
                  <div className="phase-chart-container acrylic">
                    {phaseChartData.length > 0 ? (
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={phaseChartData} margin={{ left: 0, right: 8, top: 12, bottom: 4 }} barCategoryGap="20%">
                        <XAxis
                          dataKey="name"
                          tick={{ fontSize: 10, fill: 'var(--text-secondary)', fontFamily: "'Inter', sans-serif" }}
                          axisLine={{ stroke: 'var(--chart-grid)' }}
                          tickLine={false}
                        />
                        <YAxis
                          domain={[0, 100]}
                          tick={{ fontSize: 10, fill: 'var(--text-muted)', fontFamily: "'JetBrains Mono', monospace" }}
                          axisLine={false} tickLine={false} width={28}
                        />
                        <Tooltip
                          content={<ChartTooltip valueSuffix="%" />}
                          cursor={{ fill: 'var(--chart-cursor)', radius: 4 }}
                        />
                        <Bar dataKey="score" radius={[5, 5, 0, 0]} maxBarSize={36}>
                          {phaseChartData.map((entry, idx) => (
                            <Cell key={idx} fill={phaseBarColor(entry.score)} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  ) : (
                    <div className="skeleton skeleton-box" style={{ height: '100%' }} />
                  )}
                </div>
              </div>
            )}

            <div className="overview-scores">
              <h2 className="section-header">Module Scores</h2>
              <div className="score-list">
                {MODULES.map(mod => {
                  const r = data?.module_results?.[mod.id];
                  if (!r && !isRunning) return null;
                  
                  const isThisRunning = runningModuleId === mod.id;
                  const st = r ? getModuleStatus(r) : 'idle';
                  
                  return (
                    <div key={mod.id} className={`score-row ${isThisRunning ? 'running' : ''}`} onClick={() => openModule(mod.id)}>
                      <span className={`sidebar-dot ${isThisRunning ? 'running' : st}`} />
                      <span className="score-row-name">{mod.shortName}</span>
                      {r ? (
                        <span className="score-row-value" style={{ color: `var(--status-${st === 'error' ? 'fail' : st})` }}>
                          {typeof r.score === 'number' ? `${r.score.toFixed(1)}%` : '—'}
                        </span>
                      ) : (
                        <div className="skeleton skeleton-text" style={{ width: 40, height: 14, margin: 0 }} />
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          <h2 className="section-header">Module Results</h2>
          <div className="module-grid">
            {MODULES.map(mod => (
              <ModuleCard
                key={mod.id}
                module={mod}
                result={data?.module_results?.[mod.id]}
                onClick={() => openModule(mod.id)}
                isRunning={runningModuleId === mod.id || (isRunning && !data?.module_results?.[mod.id])}
              />
            ))}
          </div>
          </div>
        )}
      </div>

      {/* Detail modal */}
      {!showUpload && activeModuleId && (
        <ModuleDetail
          module={activeModule}
          result={activeResult}
          onClose={closeModule}
          metricsData={metricsData}
          onRunModule={(id) => runPipeline(id)}
          isRunning={isRunning && runningModuleId === activeModuleId}
        />
      )}
    </div>
  );
}
