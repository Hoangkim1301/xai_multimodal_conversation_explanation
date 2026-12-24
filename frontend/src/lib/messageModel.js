/**
 * Module-level store of the model that wrote each AI message, keyed by the LangGraph message id.
 * The stream wrapper and `load` (useLangGraphRuntime.js) fill it from the messages themselves, so
 * picking another model never renames older answers.
 */

const _models = new Map();
const _listeners = new Set();

export function getMessageModel(messageId) {
  return _models.get(messageId) ?? null;
}

export function subscribeToMessageModels(listener) {
  _listeners.add(listener);
  return () => {
    _listeners.delete(listener);
  };
}

/** Records `[messageId, modelName]` pairs. */
export function recordMessageModels(pairs) {
  const changed = pairs.filter(([id, model]) => _models.get(id) !== model);
  if (!changed.length) return;
  for (const [id, model] of changed) _models.set(id, model);
  _listeners.forEach((fn) => fn());
}
