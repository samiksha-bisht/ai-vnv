/**
 * clientStorage.js
 * 
 * IndexedDB-backed storage for AI V&V uploads.
 * Stores model files, dataset files, and pipeline configs entirely in the
 * browser so nothing persists on the server after a pipeline run.
 *
 * Uses the raw IndexedDB API (no external dependencies) with a thin
 * promise wrapper for ergonomics.
 */

const DB_NAME = 'vnv_client_storage';
const DB_VERSION = 1;
const STORE_NAME = 'uploads';

// ── Helpers ──────────────────────────────────────────────────────────────

function openDB() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);

    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: 'id' });
      }
    };

    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

function txn(mode, callback) {
  return openDB().then(db => {
    return new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, mode);
      const store = tx.objectStore(STORE_NAME);
      const result = callback(store);

      tx.oncomplete = () => resolve(result.result ?? undefined);
      tx.onerror = () => reject(tx.error);

      // If callback returned an IDBRequest, resolve with its result.
      if (result && typeof result.onsuccess !== 'undefined') {
        result.onsuccess = () => resolve(result.result);
      }
    });
  });
}

// ── Normalise ID ─────────────────────────────────────────────────────────

/** Derive a stable, filesystem-safe key from a system name. */
function normalizeId(name) {
  return (name || 'untitled')
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_|_$/g, '');
}

// ── Public API ───────────────────────────────────────────────────────────

/**
 * Save an upload entry (model blob, dataset blob, and config metadata).
 *
 * @param {string}   systemName  Human-readable system name (used as key).
 * @param {Object}   payload
 * @param {File|Blob} payload.modelFile   The model binary.
 * @param {File|Blob} [payload.datasetFile] Optional dataset file.
 * @param {Object}   payload.config       Pipeline config (domain, target_column, etc).
 */
export async function saveUpload(systemName, { modelFile, datasetFile, config }) {
  const id = normalizeId(systemName);

  // Read files into ArrayBuffers so they serialise cleanly into IndexedDB.
  const modelBuffer = modelFile ? await modelFile.arrayBuffer() : null;
  const datasetBuffer = datasetFile ? await datasetFile.arrayBuffer() : null;

  const entry = {
    id,
    systemName,
    modelFileName: modelFile?.name || null,
    modelType: modelFile?.type || null,
    modelData: modelBuffer,
    datasetFileName: datasetFile?.name || null,
    datasetType: datasetFile?.type || null,
    datasetData: datasetBuffer,
    config: config || {},
    savedAt: new Date().toISOString(),
  };

  await txn('readwrite', store => store.put(entry));
  return id;
}

/**
 * Retrieve a full upload entry (including file blobs).
 * Returns null if not found.
 */
export async function getUpload(systemName) {
  const id = normalizeId(systemName);
  const entry = await txn('readonly', store => store.get(id));
  if (!entry) return null;

  // Reconstitute File objects from stored ArrayBuffers.
  const modelFile = entry.modelData
    ? new File([entry.modelData], entry.modelFileName, { type: entry.modelType || '' })
    : null;

  const datasetFile = entry.datasetData
    ? new File([entry.datasetData], entry.datasetFileName, { type: entry.datasetType || '' })
    : null;

  return {
    id: entry.id,
    systemName: entry.systemName,
    modelFile,
    datasetFile,
    config: entry.config,
    savedAt: entry.savedAt,
  };
}

/**
 * Retrieve just the config (no file blobs) for a given system.
 * Useful for displaying history items without loading large binaries.
 */
export async function getConfig(systemName) {
  const id = normalizeId(systemName);
  const entry = await txn('readonly', store => store.get(id));
  if (!entry) return null;

  return {
    id: entry.id,
    systemName: entry.systemName,
    modelFileName: entry.modelFileName,
    datasetFileName: entry.datasetFileName,
    config: entry.config,
    savedAt: entry.savedAt,
  };
}

/**
 * List all stored uploads (metadata only — no file blobs).
 * Returns an array sorted by savedAt (newest first).
 */
export async function listUploads() {
  const entries = await txn('readonly', store => store.getAll());
  if (!entries || !Array.isArray(entries)) return [];

  return entries
    .map(e => ({
      id: e.id,
      systemName: e.systemName,
      modelFileName: e.modelFileName,
      datasetFileName: e.datasetFileName,
      config: e.config,
      savedAt: e.savedAt,
    }))
    .sort((a, b) => (b.savedAt || '').localeCompare(a.savedAt || ''));
}

/**
 * Delete a stored upload by system name.
 */
export async function deleteUpload(systemName) {
  const id = normalizeId(systemName);
  await txn('readwrite', store => store.delete(id));
}

/**
 * Check how much storage is being used (approximate).
 * Returns { used, quota } in bytes, or null if the API is unavailable.
 */
export async function getStorageEstimate() {
  if (navigator.storage && navigator.storage.estimate) {
    const est = await navigator.storage.estimate();
    return { used: est.usage, quota: est.quota };
  }
  return null;
}
