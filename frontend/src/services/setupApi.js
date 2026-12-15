// Client for the first-run LLM setup endpoints (backend: src/api/routes/setup.py).

const API_BASE = "/api";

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
