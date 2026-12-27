export const FACTORY_MODEL_NAME = "Factory machine failure (24h)";

/** The chat message behind "Ask why": it carries the input row, so no extra tool is needed. */
export function whyQuestion(machine) {
  return [
    `Why does the model "${FACTORY_MODEL_NAME}" predict "${machine.prediction}" for machine ` +
      `${machine.machine_id} (data as of ${machine.feature_time})?`,
    "Explain this input row:",
    JSON.stringify(machine.instance),
  ].join("\n");
}
