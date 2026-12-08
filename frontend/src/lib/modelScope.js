/**
 * Module-level store for the models the user lets the agent use (see utils/modelScope.js).
 *
 * The model list edits the DRAFT scope (`getModelScope` / `setModelScope`, read with
 * `useSyncExternalStore(subscribeToModelScope, getModelScope)`). The user chooses it before a
 * chat's first message: `scopeForThread` copies the draft to that chat on its first run and
 * returns the saved value on every later run, so editing the draft never changes a running chat.
 * The stream wrapper (utils/threadContextClient.js) sends it as `available_model_ids`.
 * Everything is kept in localStorage; every storage access is guarded because it can be blocked.
 */

import { parseScope } from "../utils/modelScope.js";

const STORAGE_KEY = "simxai.availableModelIds";
const THREADS_KEY = "simxai.threadModelScopes";
const MAX_THREADS = 500;

const _listeners = new Set();
let _scope = loadFromStorage();

function loadFromStorage() {
  try {
    return parseScope(globalThis.localStorage?.getItem(STORAGE_KEY));
  } catch {
    return null;
  }
}

export function getModelScope() {
  return _scope;
}

export function setModelScope(scope) {
  _scope = scope;
  try {
    if (scope === null) globalThis.localStorage?.removeItem(STORAGE_KEY);
    else globalThis.localStorage?.setItem(STORAGE_KEY, JSON.stringify(scope));
  } catch {
    // Storage blocked: the choice still applies until the page reloads.
  }
  _listeners.forEach((listener) => listener());
}

export function subscribeToModelScope(listener) {
  _listeners.add(listener);
  return () => _listeners.delete(listener);
}

const _threadScopes = loadThreadScopes();

function loadThreadScopes() {
  try {
    const parsed = JSON.parse(globalThis.localStorage?.getItem(THREADS_KEY) ?? "{}");
    return new Map(
      Object.entries(parsed).filter(([, v]) => v === null || parseScope(JSON.stringify(v)) !== null),
    );
  } catch {
    return new Map();
  }
}

/** The scope of one chat: saved from the draft at its first run, unchanged afterwards. */
export function scopeForThread(threadId) {
  if (_threadScopes.has(threadId)) return _threadScopes.get(threadId);
  _threadScopes.set(threadId, _scope);
  try {
    const entries = [..._threadScopes.entries()].slice(-MAX_THREADS);
    globalThis.localStorage?.setItem(THREADS_KEY, JSON.stringify(Object.fromEntries(entries)));
  } catch {
    // Storage blocked: the chat keeps its scope until the page reloads.
  }
  return _scope;
}
