export function getDisplayableInputFeatures(instance) {
  if (!instance || typeof instance !== "object" || Array.isArray(instance)) {
    return [];
  }

  return Object.entries(instance).filter(([key]) => !["instance_id", "model_id"].includes(key));
}
