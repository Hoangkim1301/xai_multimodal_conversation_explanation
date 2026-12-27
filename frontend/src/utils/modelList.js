/** Pure helpers for the model list: what it shows and which models are switched on. */

/** Models whose name or dataset contains `query`, of the given modality ("all" keeps every one). */
export function filterModels(models, query, modality) {
  const needle = query.trim().toLowerCase();
  return models.filter(
    (model) =>
      (modality === "all" || model.modality === modality) &&
      `${model.name} ${model.dataset_name ?? ""}`.toLowerCase().includes(needle),
  );
}

/**
 * The scope (see modelScope.js) after switching `ids` on or off. `allIds` are the registered
 * models; with every one of them on, the scope is `null` again.
 */
export function setModelsOn(scope, allIds, ids, on) {
  const current = scope === null ? allIds : scope;
  const next = on
    ? [...new Set([...current, ...ids])]
    : current.filter((id) => !ids.includes(id));
  return allIds.every((id) => next.includes(id)) ? null : next;
}
