async function getJson(path, signal) {
  const response = await fetch(`/api/factory${path}`, { signal });
  const body = await response.json().catch(() => null);
  if (!response.ok || !body) {
    throw new Error(body?.detail ?? `The factory data could not be loaded (${response.status}).`);
  }
  return body;
}

/** `filters` is `{ line, days }`; line "all" and days 0 mean no limit. */
function query({ line, days }) {
  const params = new URLSearchParams({ days: String(days) });
  if (line !== "all") params.set("line", line);
  return `?${params}`;
}

export const getOverview = (filters, signal) => getJson(`/overview${query(filters)}`, signal);
export const getMaintenance = (filters, signal) => getJson(`/maintenance${query(filters)}`, signal);
export const getPipeline = (signal) => getJson("/pipeline", signal);
export const getHistory = (machineId, days, signal) =>
  getJson(`/machines/${machineId}/history?days=${days}`, signal);
export const getAlerts = (signal) => getJson("/alerts", signal);
