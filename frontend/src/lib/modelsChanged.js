// Tells the parts of the UI that show the model list to read it again.
const listeners = new Set();

export function onModelsChanged(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function notifyModelsChanged() {
  for (const listener of listeners) listener();
}
