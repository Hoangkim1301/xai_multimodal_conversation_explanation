/**
 * Module-level store of the tokens the server reported for each AI message, keyed by the
 * LangGraph message id. The stream wrapper and `load` (useLangGraphRuntime.js) fill it; the
 * composer's context ring reads it with `useSyncExternalStore`. Keyed by message id, so a new
 * chat, a thread switch or an edit needs no reset: the ring looks up the messages on screen.
 */

const _tokens = new Map();
const _listeners = new Set();
let _version = 0;

export function getContextTokens() {
  return _tokens;
}

/** Changes whenever tokens are recorded: the snapshot for `useSyncExternalStore`. */
export function getContextTokensVersion() {
  return _version;
}

export function subscribeToContextTokens(listener) {
  _listeners.add(listener);
  return () => {
    _listeners.delete(listener);
  };
}

/** Records `[messageId, tokens]` pairs. */
export function recordContextTokens(pairs) {
  if (!pairs.length) return;
  for (const [id, tokens] of pairs) _tokens.set(id, tokens);
  _version += 1;
  _listeners.forEach((fn) => fn());
}
