// Client for the first-run LLM setup endpoints (backend: src/api/routes/setup.py).

import { refreshHealth } from "./api.js";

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

/** The model options: `{ llm_context_window, thinking_enabled }`. */
export async function getPreferences() {
  const response = await fetch(`${API_BASE}/setup/preferences`);
  if (!response.ok) {
    throw new Error(`Could not read the settings (HTTP ${response.status}).`);
  }
  return response.json();
}

/** Saves the given model options and resolves with all of them. */
export async function savePreferences(changes) {
  const response = await fetch(`${API_BASE}/setup/preferences`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(changes),
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(
      typeof body.detail === "string" ? body.detail : `Saving failed (HTTP ${response.status}).`
    );
  }
  refreshHealth();
  _savedListeners.forEach((listener) => listener());
  return body;
}

/** The optional agent features and whether saving them restarts the agent by itself. */
export async function getFeatures() {
  const response = await fetch(`${API_BASE}/setup/features`);
  if (!response.ok) {
    throw new Error(`Could not read the features (HTTP ${response.status}).`);
  }
  return response.json();
}

/** Saves the features. With automatic restart, resolves once the agent answers again. */
export async function saveFeatures(features) {
  const response = await fetch(`${API_BASE}/setup/features`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(features),
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(
      typeof body.detail === "string" ? body.detail : `Saving failed (HTTP ${response.status}).`
    );
  }
  if (body.automatic_restart) await waitForAgent();
  _savedListeners.forEach((listener) => listener());
  return body;
}

/** The embedding model for document search: `{ mode, model, base_url, api_key_set }`. */
export async function getEmbedding() {
  const response = await fetch(`${API_BASE}/setup/embedding`);
  if (!response.ok) {
    throw new Error(`Could not read the embedding model (HTTP ${response.status}).`);
  }
  return response.json();
}

/** Saves the embedding model. The server tries it first, then restarts the agent. */
export async function saveEmbedding(embedding) {
  const response = await fetch(`${API_BASE}/setup/embedding`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(embedding),
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(
      typeof body.detail === "string" ? body.detail : `Saving failed (HTTP ${response.status}).`
    );
  }
  await waitForAgent();
  return body;
}

async function waitForAgent() {
  const url = `${import.meta.env.VITE_LANGGRAPH_API_URL || "http://localhost:8123"}/ok`;
  for (let attempt = 0; attempt < 60; attempt += 1) {
    const ready = await fetch(url).then((r) => r.ok, () => false);
    if (ready) return;
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
  throw new Error("Saved, but the agent has not come back. Restart the app.");
}

async function changeMcpServers(path, options) {
  const response = await fetch(`${API_BASE}/setup/mcp${path}`, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(
      typeof body.detail === "string" ? body.detail : `Saving failed (HTTP ${response.status}).`
    );
  }
  if (body.automatic_restart && body.mcp_enabled) await waitForAgent();
  return body;
}

/** Adds an MCP server reached by URL. Resolves with the features. */
export function addMcpServer(server) {
  return changeMcpServers("", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(server),
  });
}

export function removeMcpServer(name) {
  return changeMcpServers(`/${encodeURIComponent(name)}`, { method: "DELETE" });
}
