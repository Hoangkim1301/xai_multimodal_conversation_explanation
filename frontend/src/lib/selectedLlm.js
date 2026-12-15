/**
 * The chat model the user picked in the composer (a name the server lists at `/models`).
 * Kept in localStorage and sent with every run as `llm_model` (utils/threadContextClient.js);
 * `null` means the server's configured default. Read it in React with
 * `useSyncExternalStore(subscribeToSelectedLlm, getSelectedLlm)`.
 */

const STORAGE_KEY = "simxai.llmModel";
const _listeners = new Set();

function load() {
  try {
    return globalThis.localStorage?.getItem(STORAGE_KEY) || null;
  } catch {
    return null;
  }
}

let _selected = load();

export function getSelectedLlm() {
  return _selected;
}

export function setSelectedLlm(name) {
  _selected = name || null;
  try {
    if (_selected === null) globalThis.localStorage?.removeItem(STORAGE_KEY);
    else globalThis.localStorage?.setItem(STORAGE_KEY, _selected);
  } catch {
    // Storage blocked: the choice still applies until the page reloads.
  }
  _listeners.forEach((listener) => listener());
}

export function subscribeToSelectedLlm(listener) {
  _listeners.add(listener);
  return () => _listeners.delete(listener);
}
