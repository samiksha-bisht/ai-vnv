import { useState, useRef, useEffect, useMemo } from "react";
import { HugeiconsIcon } from '@hugeicons/react';
import { CloudUploadIcon, File01Icon, PlayIcon, ArrowDown01Icon, CheckmarkCircle01Icon, Shield01Icon } from '@hugeicons/core-free-icons';
import { toast } from 'sonner';
import { saveUpload, getUpload } from '../utils/clientStorage';

const DOMAIN_OPTIONS = [
  { value: 'defence', label: 'Defence / Military', desc: 'Weapon, Radar, EW, Target Tracking & C4I Systems' },
  { value: 'aerospace', label: 'Aerospace / Avionics', desc: 'UAV Flight Controls, Mission Autonomy & Avionics' },
  { value: 'medical', label: 'Medical / Healthcare', desc: 'Diagnostics, Patient Monitoring & Clinical Decision AI' },
  { value: 'financial', label: 'Financial / FinTech', desc: 'Credit Underwriting, Fraud Detection & Risk Scoring' },
  { value: 'automotive', label: 'Automotive / Autonomous', desc: 'Autonomous Vehicles, ADAS & Fleet Robotics' },
  { value: 'general', label: 'General AI', desc: 'Standard ML/AI Models & General Analytics' },
];

const SYSTEM_CL_OPTIONS = [
  { value: 'CL1', label: 'CL1 — Unacceptable', desc: 'Death, permanent disability, irreversible environmental impact, highest security impact', color: 'var(--status-fail)' },
  { value: 'CL2', label: 'CL2 — High Risk', desc: 'Mission failure, permanent partial disability, significant environmental/security impact', color: 'var(--status-warning)' },
  { value: 'CL3', label: 'CL3 — Limited Risk', desc: 'Reduced mission effectiveness, injury, user discomfort, moderate loss', color: 'var(--status-warning)' },
  { value: 'CL4', label: 'CL4 — Minimal Risk', desc: 'User discomfort, low monetary loss, negligible impact on security', color: 'var(--accent)' },
  { value: 'CL5', label: 'CL5 — No Risk', desc: 'No user discomfort, no monetary loss, no impact on security', color: 'var(--status-pass)' },
];

const AI_MODULE_CL_OPTIONS = [
  { value: 'AICL_H', label: 'AICL_H (High Impact)', desc: 'Direct/critical decision path majorly affecting mission outcome' },
  { value: 'AICL_M', label: 'AICL_M (Medium Impact)', desc: 'Decision support or secondary control; no major effect on outcome' },
  { value: 'AICL_L', label: 'AICL_L (Low Impact)', desc: 'Does not affect mission output; contributes to user experience/advisory' },
];

const SAFETY_OPTIONS = [
  { value: 'standard', label: 'Standard Safety', desc: 'Baseline operational safety and functional testing' },
  { value: 'high', label: 'High Safety (ISO 26262 / IEEE)', desc: 'Formal safety hazard analysis and standards compliance' },
  { value: 'critical', label: 'Critical / Fail-Safe (FMEA)', desc: 'Full Failure Mode and Effects Analysis with fail-safe recovery' },
];

const SECURITY_OPTIONS = [
  { value: 'standard', label: 'Standard Security (STRIDE)', desc: 'Threat modeling covering Spoofing, Tampering, Repudiation, Info Disclosure, DoS, Elevation' },
  { value: 'high', label: 'High Security (STRIDE + DREAD)', desc: 'STRIDE threat modeling plus quantitative DREAD vulnerability scoring' },
  { value: 'critical', label: 'Critical Security (Adversarial + DREAD)', desc: 'Adversarial evasion testing, perturbation resilience & full DREAD matrix' },
];

/**
 * Compute the DRDO Table 3 V&V Rigor Level based on System CL and AI Module Criticality
 */
function deriveTable3Rigor(systemCL, moduleCL) {
  if (systemCL === 'CL1' || systemCL === 'CL2') {
    if (moduleCL === 'AICL_H') {
      return {
        level: 'AIVV_C (Complete)',
        type: 'rigor-c',
        desc: 'Mandates testing with real scenario coverage, explainability, regulatory compliance, fail-safe mechanisms, and complete re-verification on every update (Table 4).'
      };
    }
    if (moduleCL === 'AICL_M') {
      return {
        level: 'AIVV_E (Extensive)',
        type: 'rigor-e',
        desc: 'Exhaustive testing including robustness, fairness, bias detection, and adversarial resilience across operational conditions (Table 4).'
      };
    }
    return {
      level: 'AIVV_N (Normal)',
      type: 'rigor-n',
      desc: 'Focuses on functional validation, performance, usability, and data quality checks (Table 4).'
    };
  }
  if (systemCL === 'CL3') {
    if (moduleCL === 'AICL_H') {
      return {
        level: 'AIVV_E (Extensive)',
        type: 'rigor-e',
        desc: 'Exhaustive testing including robustness, fairness, bias detection, and adversarial resilience across operational conditions (Table 4).'
      };
    }
    return {
      level: 'AIVV_N (Normal)',
      type: 'rigor-n',
      desc: 'Focuses on functional validation, performance, usability, and data quality checks (Table 4).'
    };
  }
  return {
    level: 'AIVV_N (Normal)',
    type: 'rigor-n',
    desc: 'Focuses on functional validation, performance, usability, and data quality checks (Table 4).'
  };
}

/**
 * Reusable Custom Dropdown Component
 */
function CustomSelect({ label, value, options, onChange, placeholder = 'Select...' }) {
  const [open, setOpen] = useState(false);
  const dropdownRef = useRef(null);

  useEffect(() => {
    const handleClickOutside = (e) => {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target)) {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const selectedOpt = options.find(o => o.value === value);

  return (
    <div className="form-group">
      {label && <label>{label}</label>}
      <div className="custom-dropdown" ref={dropdownRef}>
        <button
          type="button"
          className="custom-dropdown-trigger"
          onClick={() => setOpen(prev => !prev)}
        >
          <span style={{ fontWeight: 500 }}>{selectedOpt?.label || placeholder}</span>
          <HugeiconsIcon
            icon={ArrowDown01Icon}
            size={16}
            style={{ transition: 'transform 0.2s', transform: open ? 'rotate(180deg)' : 'none' }}
          />
        </button>
        {open && (
          <div className="custom-dropdown-menu">
            {options.map(opt => (
              <div
                key={opt.value}
                className={`custom-dropdown-item ${value === opt.value ? 'active' : ''}`}
                onClick={() => {
                  onChange(opt.value);
                  setOpen(false);
                }}
              >
                <div className="custom-dropdown-title">{opt.label}</div>
                {opt.desc && <div className="custom-dropdown-subtitle">{opt.desc}</div>}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

export default function UploadView({ onUploadComplete, onRunDemo, onRunDemo2, isUploading, lastSystemName }) {
  const [modelFile, setModelFile] = useState(null);
  const [datasetFile, setDatasetFile] = useState(null);
  const [systemName, setSystemName] = useState('My AI System');
  const [domain, setDomain] = useState('defence');
  const [targetColumn, setTargetColumn] = useState('');
  
  // DRDO-specific configuration parameters
  const [systemCL, setSystemCL] = useState('CL3');
  const [aiModuleCL, setAiModuleCL] = useState('AICL_M');
  const [safetyLevel, setSafetyLevel] = useState('standard');
  const [securityLevel, setSecurityLevel] = useState('standard');

  // Track whether files were restored from IndexedDB
  const [modelCached, setModelCached] = useState(false);
  const [datasetCached, setDatasetCached] = useState(false);

  const modelInputRef = useRef(null);
  const dataInputRef = useRef(null);

  // Compute derived Table 3 Rigor live
  const derivedRigor = useMemo(() => deriveTable3Rigor(systemCL, aiModuleCL), [systemCL, aiModuleCL]);

  // On mount, try to restore the last upload from IndexedDB
  useEffect(() => {
    if (!lastSystemName) return;

    getUpload(lastSystemName).then(cached => {
      if (!cached) return;

      if (cached.modelFile) {
        setModelFile(cached.modelFile);
        setModelCached(true);
      }
      if (cached.datasetFile) {
        setDatasetFile(cached.datasetFile);
        setDatasetCached(true);
      }
      if (cached.config) {
        setSystemName(cached.systemName || 'My AI System');
        setDomain(cached.config.application_domain || 'defence');
        setTargetColumn(cached.config.target_column || '');
        if (cached.config.criticality_level) setSystemCL(cached.config.criticality_level);
        if (cached.config.ai_module_criticality) setAiModuleCL(cached.config.ai_module_criticality);
        if (cached.config.safety_level) setSafetyLevel(cached.config.safety_level);
        if (cached.config.security_level) setSecurityLevel(cached.config.security_level);
      }
    }).catch(() => {
      // IndexedDB unavailable — ignore silently
    });
  }, [lastSystemName]);

  const handleDragOver = (e) => e.preventDefault();

  const handleDropModel = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      setModelFile(e.dataTransfer.files[0]);
      setModelCached(false);
    }
  };

  const handleDropData = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      setDatasetFile(e.dataTransfer.files[0]);
      setDatasetCached(false);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!modelFile) {
      toast.error('Model file is required.');
      return;
    }

    // Save files + config to IndexedDB before uploading to server
    const config = {
      system_name: systemName,
      application_domain: domain,
      target_column: targetColumn,
      criticality_level: systemCL,
      ai_module_criticality: aiModuleCL,
      safety_level: safetyLevel,
      security_level: securityLevel,
    };

    try {
      await saveUpload(systemName, {
        modelFile,
        datasetFile,
        config,
      });
    } catch (err) {
      console.warn('Failed to cache upload in IndexedDB:', err);
    }

    const formData = new FormData();
    formData.append('model_file', modelFile);
    if (datasetFile) {
      formData.append('dataset_file', datasetFile);
    }
    formData.append('system_name', systemName);
    formData.append('application_domain', domain);
    formData.append('target_column', targetColumn);
    formData.append('criticality_level', systemCL);
    formData.append('ai_module_criticality', aiModuleCL);
    formData.append('safety_level', safetyLevel);
    formData.append('security_level', securityLevel);

    onUploadComplete(formData);
  };

  return (
    <div className="main-content" style={{ display: 'flex', justifyContent: 'center' }}>
      <div style={{ width: '100%', maxWidth: '780px' }}>
        <div className="system-name-container">
          <h1 className="system-name-header">New Assessment</h1>
        </div>
        <div className="upload-card acrylic">
          <p className="upload-subtitle">
            Upload your AI model and test dataset, configure system criticality, and evaluate all verification and validation modules per DRDO Guidelines.
          </p>

          <form onSubmit={handleSubmit} className="upload-form">
            <div className="upload-dropzones">
              {/* Model Upload */}
              <div
                className={`dropzone ${modelFile ? 'has-file' : ''}`}
                onDragOver={handleDragOver}
                onDrop={handleDropModel}
                onClick={() => modelInputRef.current?.click()}
              >
                <input
                  type="file"
                  ref={modelInputRef}
                  onChange={(e) => { setModelFile(e.target.files[0]); setModelCached(false); }}
                  hidden
                  accept=".joblib,.pkl,.onnx,.h5,.pt"
                />
                <HugeiconsIcon icon={CloudUploadIcon} size={32} className="dropzone-icon" />
                <div className="dropzone-text">
                  {modelFile ? (
                    <span className="file-name">
                      <HugeiconsIcon icon={File01Icon} size={14} style={{ display: 'inline', marginRight: 4, verticalAlign: 'text-bottom' }} /> {modelFile.name}
                      {modelCached && (
                        <span className="cached-badge">
                          <HugeiconsIcon icon={CheckmarkCircle01Icon} size={12} style={{ marginRight: 3, verticalAlign: 'text-bottom' }} />
                          Saved locally
                        </span>
                      )}
                    </span>
                  ) : (
                    <><strong>Model Binary</strong> (.joblib, .pkl, .onnx, .h5)<br /><span>Drag & drop or click to browse</span></>
                  )}
                </div>
              </div>

              {/* Dataset Upload */}
              <div
                className={`dropzone ${datasetFile ? 'has-file' : ''}`}
                onDragOver={handleDragOver}
                onDrop={handleDropData}
                onClick={() => dataInputRef.current?.click()}
              >
                <input
                  type="file"
                  ref={dataInputRef}
                  onChange={(e) => { setDatasetFile(e.target.files[0]); setDatasetCached(false); }}
                  hidden
                  accept=".csv,.json,.parquet"
                />
                <HugeiconsIcon icon={CloudUploadIcon} size={32} className="dropzone-icon" />
                <div className="dropzone-text">
                  {datasetFile ? (
                    <span className="file-name">
                      <HugeiconsIcon icon={File01Icon} size={14} style={{ display: 'inline', marginRight: 4, verticalAlign: 'text-bottom' }} /> {datasetFile.name}
                      {datasetCached && (
                        <span className="cached-badge">
                          <HugeiconsIcon icon={CheckmarkCircle01Icon} size={12} style={{ marginRight: 3, verticalAlign: 'text-bottom' }} />
                          Saved locally
                        </span>
                      )}
                    </span>
                  ) : (
                    <><strong>Test Dataset</strong> (.csv, .json, .parquet)<br /><span>Used for bias, privacy, OOD & robustness tests</span></>
                  )}
                </div>
              </div>
            </div>

            <div className="form-row">
              <div className="form-group">
                <label>System / Project Name</label>
                <input
                  type="text"
                  value={systemName}
                  onChange={(e) => setSystemName(e.target.value)}
                  placeholder="e.g. Radar Target Classifier, Loan Risk Model"
                  required
                />
              </div>
              <CustomSelect
                label="Application Domain (Industry)"
                value={domain}
                options={DOMAIN_OPTIONS}
                onChange={setDomain}
              />
            </div>

            <div className="form-group" style={{ marginBottom: 24 }}>
              <label>Target Column <span className="label-hint">(Exact label/prediction column name in dataset)</span></label>
              <input
                type="text"
                value={targetColumn}
                onChange={(e) => setTargetColumn(e.target.value)}
                placeholder="e.g. is_malware, approved, status, diagnosis"
                required={!!datasetFile}
              />
            </div>

            {/* DRDO Guidelines Classification Section */}
            <div className="drdo-config-card">
              <div className="drdo-section-title">
                <span>DRDO Classification & Rigor Settings</span>
                <span className="table-ref">DRDO Tables 1, 2 & 3</span>
              </div>

              {/* System Criticality Level (Table 1) */}
              <div>
                <label style={{ display: 'block', marginBottom: 8, fontSize: 13, fontWeight: 500 }}>
                  System Criticality Level (Table 1)
                  <span className="label-hint" style={{ display: 'block', marginTop: 2 }}>
                    Determines safety & operational failure consequences
                  </span>
                </label>
                <div className="drdo-pill-row">
                  {SYSTEM_CL_OPTIONS.map(opt => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`drdo-pill-btn ${systemCL === opt.value ? 'active' : ''}`}
                      onClick={() => setSystemCL(opt.value)}
                    >
                      <span className="drdo-pill-name" style={{ color: systemCL === opt.value ? opt.color : 'inherit' }}>
                        {opt.value}
                      </span>
                      <span className="drdo-pill-desc">{opt.desc}</span>
                    </button>
                  ))}
                </div>
              </div>

              {/* AI Module Criticality (Table 2) */}
              <div>
                <label style={{ display: 'block', marginBottom: 8, fontSize: 13, fontWeight: 500 }}>
                  AI Module Criticality (Table 2)
                  <span className="label-hint" style={{ display: 'block', marginTop: 2 }}>
                    Judged by whether the AI module is in the direct decision/actuation path
                  </span>
                </label>
                <div className="drdo-pill-row">
                  {AI_MODULE_CL_OPTIONS.map(opt => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`drdo-pill-btn ${aiModuleCL === opt.value ? 'active' : ''}`}
                      onClick={() => setAiModuleCL(opt.value)}
                    >
                      <span className="drdo-pill-name">{opt.value.replace('_', ' ')}</span>
                      <span className="drdo-pill-desc">{opt.desc}</span>
                    </button>
                  ))}
                </div>
              </div>

              {/* Dynamic Table 3 Rigor Preview */}
              <div className="drdo-table3-preview">
                <div className="drdo-preview-left">
                  <span className="drdo-preview-label">Derived Table 3 V&V Rigor Level</span>
                  <span className="drdo-preview-formula">
                    {systemCL} (System) + {aiModuleCL} (AI Module)
                  </span>
                  <span className="drdo-preview-desc">
                    {derivedRigor.desc}
                  </span>
                </div>
                <div className={`drdo-rigor-badge ${derivedRigor.type}`}>
                  <HugeiconsIcon icon={Shield01Icon} size={15} />
                  <span>{derivedRigor.level}</span>
                </div>
              </div>

              {/* Safety & Security Levels with Custom Selects */}
              <div className="form-row" style={{ marginBottom: 0 }}>
                <CustomSelect
                  label="Safety Profile"
                  value={safetyLevel}
                  options={SAFETY_OPTIONS}
                  onChange={setSafetyLevel}
                />
                <CustomSelect
                  label="Security Profile (STRIDE / DREAD)"
                  value={securityLevel}
                  options={SECURITY_OPTIONS}
                  onChange={setSecurityLevel}
                />
              </div>
            </div>

            <div className="upload-actions" style={{ display: 'flex', gap: 16 }}>
              <button type="submit" className="btn btn-primary upload-submit-btn" disabled={isUploading} style={{ flex: 2 }}>
                {isUploading ? 'Uploading & Starting Pipeline...' : 'Upload & Run DRDO Pipeline'}
              </button>
              <button type="button" className="btn upload-demo-btn" disabled={isUploading} onClick={onRunDemo} style={{ flex: 1, justifyContent: 'center' }}>
                <HugeiconsIcon icon={PlayIcon} size={16} style={{ marginRight: 6 }} /> Demo 1 (Airlines)
              </button>
              <button type="button" className="btn upload-demo-btn" disabled={isUploading} onClick={onRunDemo2} style={{ flex: 1, justifyContent: 'center' }}>
                <HugeiconsIcon icon={PlayIcon} size={16} style={{ marginRight: 6 }} /> Demo 2 (Loan)
              </button>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}
