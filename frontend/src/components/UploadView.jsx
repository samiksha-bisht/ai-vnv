import { useState, useRef, useEffect } from "react";
import { HugeiconsIcon } from '@hugeicons/react';
import { CloudUploadIcon, File01Icon, Alert01Icon, PlayIcon, ArrowDown01Icon, CheckmarkCircle01Icon } from '@hugeicons/core-free-icons';
import { toast } from 'sonner';
import { saveUpload, getUpload } from '../utils/clientStorage';

const DOMAIN_OPTIONS = [
  { value: 'general', label: 'General AI' },
  { value: 'medical', label: 'Medical / Healthcare' },
  { value: 'financial', label: 'Financial / FinTech' },
  { value: 'automotive', label: 'Automotive / Autonomous' },
  { value: 'aerospace', label: 'Aerospace / Defense' },
];

export default function UploadView({ onUploadComplete, onRunDemo, onRunDemo2, isUploading, lastSystemName }) {
  const [modelFile, setModelFile] = useState(null);
  const [datasetFile, setDatasetFile] = useState(null);
  const [systemName, setSystemName] = useState('My AI System');
  const [domain, setDomain] = useState('general');
  const [targetColumn, setTargetColumn] = useState('');
  const [dropdownOpen, setDropdownOpen] = useState(false);
  
  // Track whether files were restored from IndexedDB
  const [modelCached, setModelCached] = useState(false);
  const [datasetCached, setDatasetCached] = useState(false);

  const modelInputRef = useRef(null);
  const dataInputRef = useRef(null);
  const dropdownRef = useRef(null);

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
        setDomain(cached.config.application_domain || 'general');
        setTargetColumn(cached.config.target_column || '');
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
      setModelCached(false); // User dropped a fresh file
    }
  };

  const handleDropData = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      setDatasetFile(e.dataTransfer.files[0]);
      setDatasetCached(false);
    }
  };

  // Close dropdown on outside click
  useEffect(() => {
    const handleClickOutside = (e) => {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target)) {
        setDropdownOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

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
    };

    try {
      await saveUpload(systemName, {
        modelFile,
        datasetFile,
        config,
      });
    } catch (err) {
      console.warn('Failed to cache upload in IndexedDB:', err);
      // Non-fatal — continue with the upload
    }

    const formData = new FormData();
    formData.append('model_file', modelFile);
    if (datasetFile) {
      formData.append('dataset_file', datasetFile);
    }
    formData.append('system_name', systemName);
    formData.append('application_domain', domain);
    formData.append('target_column', targetColumn);

    onUploadComplete(formData);
  };

  const selectedDomainLabel = DOMAIN_OPTIONS.find(d => d.value === domain)?.label || 'Select Domain';

  return (
    <div className="main-content" style={{ display: 'flex', justifyContent: 'center' }}>
      <div style={{ width: '100%', maxWidth: '700px' }}>
        <div className="system-name-container">
          <h1 className="system-name-header">New Assessment</h1>
        </div>
        <div className="upload-card acrylic">
          <p className="upload-subtitle">Upload your AI model and evaluation dataset to begin the verification and validation pipeline.</p>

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
                  <><strong>Model File</strong> (.joblib, .pkl, .onnx)<br /><span>Drag & drop or click to browse</span></>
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
                  <><strong>Test Dataset</strong> (.csv, .json)<br /><span>Required for fairness, privacy & robustness</span></>
                )}
              </div>
            </div>
          </div>

          <div className="form-row">
            <div className="form-group">
              <label>System Name</label>
              <input type="text" value={systemName} onChange={(e) => setSystemName(e.target.value)} required />
            </div>
            <div className="form-group">
              <label>Application Domain</label>
              <div className="custom-dropdown" ref={dropdownRef}>
                <button
                  type="button"
                  className="custom-dropdown-trigger"
                  onClick={() => setDropdownOpen(prev => !prev)}
                >
                  <span>{selectedDomainLabel}</span>
                  <HugeiconsIcon icon={ArrowDown01Icon} size={16} style={{ transition: 'transform 0.2s', transform: dropdownOpen ? 'rotate(180deg)' : 'none' }} />
                </button>
                {dropdownOpen && (
                  <div className="custom-dropdown-menu">
                    {DOMAIN_OPTIONS.map(opt => (
                      <div
                        key={opt.value}
                        className={`custom-dropdown-item ${domain === opt.value ? 'active' : ''}`}
                        onClick={() => {
                          setDomain(opt.value);
                          setDropdownOpen(false);
                        }}
                      >
                        {opt.label}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>

          <div className="form-group" style={{ marginBottom: 32 }}>
            <label>Target Column <span className="label-hint">(The exact column name your model predicts)</span></label>
            <input
              type="text"
              value={targetColumn}
              onChange={(e) => setTargetColumn(e.target.value)}
              placeholder="e.g. is_malware, diagnosis, price"
              required={!!datasetFile}
            />
          </div>

          <div className="upload-actions" style={{ display: 'flex', gap: 16 }}>
            <button type="submit" className="btn btn-primary upload-submit-btn" disabled={isUploading} style={{ flex: 2 }}>
              {isUploading ? 'Uploading & Starting Pipeline...' : 'Upload & Run Pipeline'}
            </button>
            <button type="button" className="btn upload-demo-btn" disabled={isUploading} onClick={onRunDemo} style={{ flex: 1, justifyContent: 'center' }}>
              <HugeiconsIcon icon={PlayIcon} size={16} style={{ marginRight: 6 }} /> Demo 1 (Cyber)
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
