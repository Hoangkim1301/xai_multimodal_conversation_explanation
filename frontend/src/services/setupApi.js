// Client for the first-run LLM setup endpoints (backend: src/api/routes/setup.py).

const API_BASE = "/api";
const _savedListeners = new Set();

/** Calls `listener` after the LLM connection is saved. Returns the unsubscribe function. */
export function onLlmSetupSaved(listener) {
  _savedListeners.add(listener);
  return () => _savedListeners.delete(listener);
}

/**
 * Probes unsaved settings. Resolves with `{ reachable, message, models }`.
 */
export async function checkLlmSetup({ provider, base_url, api_key }) {
  const response = await fetch(`${API_BASE}/setup/check`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ provider, base_url, api_key }),
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(
      typeof body.detail === "string" ? body.detail : `Check failed (HTTP ${response.status}).`
    );
  }
  return body;
}

export async function getSetupStatus() {
  const response = await fetch(`${API_BASE}/setup/status`);
  if (!response.ok) {
    throw new Error(`Could not read setup status (HTTP ${response.status}).`);
  }
  return response.json();
}

/**
 * Saves the LLM connection. Resolves with `{ saved, check }`.
 * Rejects with an Error whose `.check` holds the probe result when the endpoint is unreachable,
 * so the form can offer "Save anyway".
 */
export async function saveLlmSetup(payload) {
  const response = await fetch(`${API_BASE}/setup/llm`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = body.detail;
    const message =
      typeof detail === "string"
        ? detail
        : detail?.message ?? `Saving failed (HTTP ${response.status}).`;
    const error = new Error(message);
    error.check = typeof detail === "object" ? detail?.check ?? null : null;
    throw error;
  }
  _savedListeners.forEach((listener) => listener());
  return body;
}

/**
 * The server's model names (`GET {base_url}/models`) and the configured default model.
 * `models` is empty when the server cannot be reached.
 */
export async function getLlmModels(signal) {
  const response = await fetch(`${API_BASE}/setup/models`, { signal });
  if (!response.ok) return { models: [], default: null };
  const body = await response.json().catch(() => ({}));
  return {
    models: Array.isArray(body.models) ? body.models : [],
    default: typeof body.default === "string" ? body.default : null,
  };
}
