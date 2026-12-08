/**
 * Pure helpers for the "models available to the agent" choice.
 *
 * A scope is `null` (every registered model), an empty array (no model) or an array of
 * model IDs (only those). The agent still picks the right model among the available ones.
 */

export function isModelOn(scope, modelId) {
  return scope === null || scope.includes(modelId);
}

/**
 * The scope after switching one model on or off. `allIds` are the registered models.
 * Switching on the last missing model returns `null`, so a model uploaded later is
 * available too, as it was before the user touched the switches.
 */
export function toggleModel(scope, allIds, modelId) {
  const current = scope === null ? allIds : scope;
  const next = current.includes(modelId)
    ? current.filter((id) => id !== modelId)
    : [...current, modelId];
  return allIds.every((id) => next.includes(id)) ? null : next;
}

/** One-line summary for the model list header. */
export function describeScope(scope, allIds) {
  if (scope === null) return "All models available";
  const count = allIds.filter((id) => scope.includes(id)).length;
  if (count === 0) return "All models off";
  return `${count} of ${allIds.length} models available`;
}

/** Reads a stored scope; anything that is not null or an array of strings means "all". */
export function parseScope(raw) {
  if (raw === null || raw === undefined) return null;
  try {
    const value = JSON.parse(raw);
    return Array.isArray(value) && value.every((id) => typeof id === "string") ? value : null;
  } catch {
    return null;
  }
}
