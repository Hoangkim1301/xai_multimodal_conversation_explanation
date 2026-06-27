/**
 * Module-level step store for the agent's current action step.
 *
 * Uses `useSyncExternalStore` pattern for React integration:
 *   const step = useSyncExternalStore(subscribeToAgentStep, getAgentStep);
 *
 * The stream wrapper (useLangGraphRuntime.js) calls setAgentStep() when
 * it receives custom step events from the backend LangGraph nodes.
 */

let _currentStep = null;
const _listeners = new Set();

export function getAgentStep() {
  return _currentStep;
}

export function subscribeToAgentStep(listener) {
  _listeners.add(listener);
  return () => {
    _listeners.delete(listener);
  };
}

export function setAgentStep(step) {
  _currentStep = step;
  _listeners.forEach((fn) => fn(step));
}

export function clearAgentStep() {
  _currentStep = null;
  _listeners.forEach((fn) => fn(null));
}
