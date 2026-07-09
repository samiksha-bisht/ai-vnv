import { MODULES, MODULE_CATEGORIES, getModuleStatus } from '../data/moduleConfig';
import { HugeiconsIcon } from '@hugeicons/react';
import { SidebarLeftIcon, PlusSignIcon, PlayIcon, Sun01Icon, Moon01Icon, Cancel01Icon, RepeatIcon } from '@hugeicons/core-free-icons';

/**
 * Sidebar — persistent left panel with heading, nav buttons, and module list.
 */
export default function Sidebar({
  moduleResults, activeModuleId,
  onSelectModule, onNewAssessment, theme, onToggleTheme, onRunPipeline, isRunning,
  isUploadView, uploadHistory, onLoadHistoryItem, onDeleteHistoryItem, onRerunFromCache,
  openMobile = false, onCloseMobile = null
}) {
  const grouped = MODULE_CATEGORIES.map(cat => ({
    category: cat,
    modules: MODULES.filter(m => m.category === cat),
  })).filter(g => g.modules.length > 0);

  const handleSelectModule = (id) => {
    onSelectModule(id);
    if (onCloseMobile) onCloseMobile();
  };

  const handleNewAssessment = () => {
    onNewAssessment();
    if (onCloseMobile) onCloseMobile();
  };

  const handleLoadHistoryItem = (item) => {
    onLoadHistoryItem(item);
    if (onCloseMobile) onCloseMobile();
  };

  return (
    <nav className={`sidebar acrylic ${openMobile ? 'open-mobile' : ''}`} aria-label="Module navigation" style={{ overflow: 'hidden' }}>
      <div style={{ flexShrink: 0 }}>
        {/* Header row: title + theme toggle */}
        <div className="sidebar-header">
          <span className="sidebar-logo" style={{ fontSize: '18px', fontWeight: 700 }}>V&amp;V Dashboard</span>
          <div style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
            <button
              className="btn-icon"
              onClick={onToggleTheme}
              aria-label="Toggle theme"
              id="theme-toggle-btn"
            >
              {theme === 'dark' ? <HugeiconsIcon icon={Sun01Icon} size={22} /> : <HugeiconsIcon icon={Moon01Icon} size={22} />}
            </button>
            {onCloseMobile && (
              <button
                className="sidebar-close-btn"
                onClick={onCloseMobile}
                aria-label="Close sidebar"
              >
                <HugeiconsIcon icon={Cancel01Icon} size={22} />
              </button>
            )}
          </div>
        </div>

        {/* Action buttons - hidden on upload view */}
        {!isUploadView && (
          <div style={{ padding: '12px 14px', display: 'flex', gap: 8 }}>
            <button
              className="btn btn-primary"
              style={{ flex: 1, justifyContent: 'center', opacity: isRunning ? 0.5 : 1, cursor: isRunning ? 'not-allowed' : 'pointer' }}
              onClick={handleNewAssessment}
              disabled={isRunning}
            >
              <HugeiconsIcon icon={PlusSignIcon} size={14} /> New
            </button>
            <button
              className="btn btn-primary"
              style={{ flex: 1, justifyContent: 'center' }}
              onClick={onRunPipeline}
              disabled={isRunning}
              id="run-pipeline-btn"
            >
              <HugeiconsIcon icon={PlayIcon} size={14} /> {isRunning ? 'Running…' : 'Run All'}
            </button>
          </div>
        )}
      </div>

      {/* Module list - hidden on upload view */}
      {isUploadView ? (
        <div className="sidebar-scroll-area" style={{ flex: 1, overflowY: 'auto', msOverflowStyle: 'none', scrollbarWidth: 'none' }}>
          <style>{`.sidebar-scroll-area::-webkit-scrollbar { display: none; }`}</style>
          <div className="sidebar-group">
            <div className="sidebar-group-label" style={{ marginTop: 16 }}>Recent Systems</div>
            {uploadHistory && uploadHistory.length > 0 ? (
              uploadHistory.map((h, i) => (
                <div 
                  key={i} 
                  className="sidebar-item" 
                  style={{ cursor: h.data ? 'pointer' : 'default', padding: '8px 16px', opacity: h.data ? 1 : 0.6, position: 'relative' }}
                  onClick={() => {
                    if (h.data) {
                      handleLoadHistoryItem(h);
                    }
                  }}
                >
                  <span className="sidebar-dot pass" style={{ marginRight: 12 }} />
                  <div style={{ display: 'flex', flexDirection: 'column', overflow: 'hidden', flex: 1 }}>
                    <span className="sidebar-item-label" style={{ fontWeight: 500, whiteSpace: 'nowrap', textOverflow: 'ellipsis', overflow: 'hidden' }}>{h.name}</span>
                    <span style={{ fontSize: '10px', color: 'var(--text-muted)' }}>{h.date}</span>
                  </div>
                  <div style={{ display: 'flex', gap: 2, alignItems: 'center', flexShrink: 0 }}>
                    {onRerunFromCache && (
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onRerunFromCache(h.name);
                        }}
                        style={{
                          background: 'transparent',
                          border: 'none',
                          color: 'var(--accent)',
                          cursor: isRunning ? 'not-allowed' : 'pointer',
                          padding: '4px',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          opacity: isRunning ? 0.4 : 0.7,
                          transition: 'opacity 0.15s',
                        }}
                        disabled={isRunning}
                        aria-label="Re-run pipeline from cached files"
                        title="Re-run pipeline"
                        onMouseEnter={(e) => { if (!isRunning) e.currentTarget.style.opacity = '1'; }}
                        onMouseLeave={(e) => { e.currentTarget.style.opacity = isRunning ? '0.4' : '0.7'; }}
                      >
                        <HugeiconsIcon icon={RepeatIcon} size={13} />
                      </button>
                    )}
                    {onDeleteHistoryItem && (
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onDeleteHistoryItem(h.name);
                        }}
                        style={{
                          background: 'transparent',
                          border: 'none',
                          color: 'var(--text-muted)',
                          cursor: 'pointer',
                          padding: '4px',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                        }}
                        aria-label="Delete history item"
                      >
                        <HugeiconsIcon icon={Cancel01Icon} size={14} />
                      </button>
                    )}
                  </div>
                </div>
              ))
            ) : (
              <div style={{ padding: '8px 16px', color: 'var(--text-muted)', fontSize: '12px' }}>
                No recent systems.
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className="sidebar-scroll-area" style={{ flex: 1, overflowY: 'auto', msOverflowStyle: 'none', scrollbarWidth: 'none' }}>
          <style>{`.sidebar-scroll-area::-webkit-scrollbar { display: none; }`}</style>
          {grouped.map(({ category, modules }) => (
            <div key={category} className="sidebar-group">
              <div className="sidebar-group-label">{category}</div>
              {modules.map(mod => {
                const result = moduleResults?.[mod.id];
                const status = getModuleStatus(result);
                return (
                  <button
                    key={mod.id}
                    className={`sidebar-item ${activeModuleId === mod.id ? 'active' : ''}`}
                    onClick={() => handleSelectModule(mod.id)}
                    id={`sidebar-${mod.id}`}
                  >
                    <span className={`sidebar-dot ${status}`} />
                    <span className="sidebar-item-label">{mod.shortName}</span>
                  </button>
                );
              })}
            </div>
          ))}
        </div>
      )}
    </nav>
  );
}
