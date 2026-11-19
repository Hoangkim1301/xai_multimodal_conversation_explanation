/**
 * Module-level store for how long each agent run took, keyed by the LangGraph
 * ID of the final assistant message of that run.
 *
 * Read with `useSyncExternalStore(subscribeToRunDuration, () => getRunDuration(id))`.
 * The stream wrapper (useLangGraphRuntime.js) calls setRunDuration() when the
 * run's stream completes. Values are also kept in localStorage so they survive
 * a page refresh; every storage access is guarded because it can be blocked.
 */

const STORAGE_KEY = "simxai.runDurations";
const MAX_STORED = 500;

const _listeners = new Set();
const _durations = loadFromStorage();

function loadFromStorage() {
  try {
    const raw = globalThis.localStorage?.getItem(STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : {};
    return new Map(Object.entries(parsed).filter(([, v]) => Number.isFinite(v)));
  } catch {
    return new Map();
  }
}

function saveToStorage() {
  try {
    const entries = [..._durations.entries()].slice(-MAX_STORED);
    globalThis.localStorage?.setItem(STORAGE_KEY, JSON.stringify(Object.fromEntries(entries)));
  } catch {
    // Storage unavailable (private mode, blocked site data): keep the in-memory value.
  }
}

export function getRunDuration(messageId) {
  return messageId ? _durations.get(messageId) : undefined;
}

export function subscribeToRunDuration(listener) {
  _listeners.add(listener);
  return () => {
    _listeners.delete(listener);
  };
}

export function setRunDuration(messageId, durationMs) {
  if (!messageId || !Number.isFinite(durationMs)) return;
  // Re-insert so the Map keeps insertion order for the storage cap.
  _durations.delete(messageId);
  _durations.set(messageId, durationMs);
  saveToStorage();
  _listeners.forEach((fn) => fn());
}
