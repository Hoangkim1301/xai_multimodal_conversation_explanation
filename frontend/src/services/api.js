import { notifyModelsChanged } from "../lib/modelsChanged.js";

const API_BASE = "/api";

export async function supportsThinkingToggle(signal) {
  const response = await fetch(`${API_BASE}/health`, { signal });
  return response.ok && (await response.json()).supports_thinking_toggle === true;
}

let healthPromise = null;

/** `GET /api/health`, fetched once; null when the backend does not answer. */
function fetchHealth() {
  healthPromise ??= fetch(`${API_BASE}/health`)
    .then((response) => (response.ok ? response.json() : null))
    .catch(() => null);
  return healthPromise;
}

/** Drops the cached health answer, after a setting it reports was changed. */
export function refreshHealth() {
  healthPromise = null;
}

/** The chat model's context window in tokens (`LLM_CONTEXT_WINDOW`); null when unavailable. */
export function fetchContextWindow() {
  return fetchHealth().then((data) =>
    Number.isFinite(data?.context_window) && data.context_window > 0 ? data.context_window : null,
  );
}

/** The configured agent model name (`AGENT_MODEL`), fetched once; null when unavailable. */
export function fetchLlmName() {
  return fetchHealth().then((data) =>
    typeof data?.llm_name === "string" && data.llm_name.trim() ? data.llm_name : null,
  );
}

// ---------------------------------------------------------------------------
// LLM switcher (cluster deployment only; the controller sits behind /modelctl)
// ---------------------------------------------------------------------------

const MODELCTL_BASE = "/modelctl";

/**
 * Returns the controller status, or null when this deployment has no switcher.
 * Throws when the controller could not be reached or answered with an error, so the caller can
 * keep its last known state instead of treating a failed poll as "no switcher".
 */
export async function getLlmStatus(signal) {
  const response = await fetch(`${MODELCTL_BASE}/status`, { signal });
  if (response.status === 404) return null;
  if (!response.ok) throw new Error(`Model controller returned ${response.status}`);
  // Without the controller the SPA fallback answers with index.html.
  if (!(response.headers.get("content-type") ?? "").includes("application/json")) return null;
  return await response.json();
}

export async function selectLlm(id) {
  const response = await fetch(`${MODELCTL_BASE}/select`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id }),
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error ?? `Could not switch model: ${response.status}`);
  return body;
}

// ---------------------------------------------------------------------------
// Model upload
// ---------------------------------------------------------------------------

export async function uploadModel(file, metadata, modelCard) {
  const formData = new FormData();
  formData.append("file", file);
  if (modelCard) formData.append("model_card", modelCard);
  formData.append("metadata", JSON.stringify(metadata));

  const response = await fetch(`${API_BASE}/upload`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? `Upload failed: ${response.status}`);
  }

  const result = await response.json();
  notifyModelsChanged();
  return result;
}

export async function inspectModelCard(file, signal) {
  const form = new FormData();
  form.append("model_card", file);
  const response = await fetch(`${API_BASE}/upload/model-card/inspect`, {
    method: "POST", body: form, signal,
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? "Could not read the model card.");
  }
  return response.json();
}

export async function inspectModel(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE}/upload/inspect`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? `Inspection failed: ${response.status}`);
  }

  return response.json();
}

// ---------------------------------------------------------------------------
// Model registry
// ---------------------------------------------------------------------------

export async function listSamples() {
  const response = await fetch(`${API_BASE}/models/samples`);
  if (!response.ok) {
    throw new Error(`Failed to list sample models: ${response.status}`);
  }
  return response.json();
}

export async function loadSamples() {
  const response = await fetch(`${API_BASE}/models/samples`, { method: "POST" });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? `Could not load the sample models: ${response.status}`);
  }
  const result = await response.json();
  notifyModelsChanged();
  return result;
}

export async function listModels() {
  const response = await fetch(`${API_BASE}/models`);
  if (!response.ok) {
    throw new Error(`Failed to list models: ${response.status}`);
  }
  return response.json();
}

export async function activateModel(modelId) {
  const response = await fetch(`${API_BASE}/models/${encodeURIComponent(modelId)}/activate`, {
    method: "POST",
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? `Activate failed: ${response.status}`);
  }
  return response.json();
}

export async function deleteModel(modelId) {
  const response = await fetch(`${API_BASE}/models/${encodeURIComponent(modelId)}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? `Delete failed: ${response.status}`);
  }
  const result = await response.json();
  notifyModelsChanged();
  return result;
}

export async function renameModel(modelId, name) {
  const response = await fetch(`${API_BASE}/models/${encodeURIComponent(modelId)}/rename`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? `Rename failed: ${response.status}`);
  }
  const result = await response.json();
  notifyModelsChanged();
  return result;
}

// ---------------------------------------------------------------------------
// Training-data upload
// ---------------------------------------------------------------------------

export async function uploadTrainingData(modelId, file) {
  const formData = new FormData();
  formData.append("model_id", modelId);
  formData.append("file", file);

  const response = await fetch(`${API_BASE}/upload/training-data`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? `Training-data upload failed: ${response.status}`);
  }

  return response.json();
}

// ---------------------------------------------------------------------------
// Per-chat instance upload
// ---------------------------------------------------------------------------

export async function uploadInstance(file, threadId, { preservePrevious = false } = {}) {
  const formData = new FormData();
  formData.append("file", file);
  if (threadId) formData.append("thread_id", threadId);
  if (preservePrevious) formData.append("preserve_previous", "true");

  const response = await fetch(`${API_BASE}/upload/instance`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? "Instance upload failed");
  }

  return response.json();
}

export async function getThreadInstance(threadId) {
  const response = await fetch(`${API_BASE}/threads/${encodeURIComponent(threadId)}/instance`);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? "Could not load the chat image");
  }
  return response.json();
}

export async function deleteThreadInstance(threadId) {
  const response = await fetch(`${API_BASE}/threads/${encodeURIComponent(threadId)}/instance`, {
    method: "DELETE",
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail ?? "Could not remove the chat image");
  }
  return response.json();
}

export function threadInstanceContentUrl(threadId) {
  return `${API_BASE}/threads/${encodeURIComponent(threadId)}/instance/content`;
}

export function threadInstanceItemContentUrl(threadId, instanceId) {
  return `${API_BASE}/threads/${encodeURIComponent(threadId)}/instances/${encodeURIComponent(instanceId)}/content`;
}

// ---------------------------------------------------------------------------
// Document RAG (called only when the RAG plugin is mounted; see App.jsx)
// ---------------------------------------------------------------------------

/**
 * True when the backend mounts the RAG routes. A missing plugin answers 404 (or the SPA fallback
 * HTML), so the RAG UI stays hidden. Any JSON answer, including 503 when the store is down, means
 * the plugin is loaded and its panel shows the error.
 */
export async function checkRagAvailable(signal) {
  const response = await fetch(`${API_BASE}/rag/documents`, { signal });
  if (response.status === 404) return false;
  return (response.headers.get("content-type") ?? "").includes("application/json");
}

/** True when the backend mounts the factory dashboard routes (FACTORY_ENABLED). */
export async function checkFactoryAvailable(signal) {
  const response = await fetch(`${API_BASE}/factory/status`, { signal });
  return (
    response.ok && (response.headers.get("content-type") ?? "").includes("application/json")
  );
}

async function ragRequest(path, init = {}) {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (response.status === 204) return null;
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed: ${response.status}`);
  }
  return body;
}

export function uploadRagDocument(file) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("confirm", "false");
  return ragRequest("/rag/uploads", { method: "POST", body: formData });
}

export function estimateRagUpload(jobId) {
  return ragRequest(`/rag/uploads/${encodeURIComponent(jobId)}/estimate`, { method: "POST" });
}

export function confirmRagUpload(jobId) {
  return ragRequest(`/rag/uploads/${encodeURIComponent(jobId)}/confirm`, { method: "POST" });
}

export function getRagJob(jobId) {
  return ragRequest(`/rag/jobs/${encodeURIComponent(jobId)}`);
}

export function cancelRagJob(jobId) {
  return ragRequest(`/rag/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
}

export async function listRagDocuments() {
  const body = await ragRequest("/rag/documents");
  return body.documents ?? [];
}

export function deleteRagDocument(documentId) {
  return ragRequest(`/rag/documents/${encodeURIComponent(documentId)}`, { method: "DELETE" });
}
