import { useCallback, useEffect, useRef, useState } from "react";
import { getLlmStatus, selectLlm } from "../../services/api";

const POLL_LOADING_MS = 3000;
const POLL_IDLE_MS = 30000;

function formatElapsed(seconds) {
  const minutes = Math.floor(seconds / 60);
  return minutes > 0 ? `${minutes}m ${seconds % 60}s` : `${seconds}s`;
}

/**
 * Lets the user pick the LLM served by the cluster's single GPU. Switching
 * unloads one model and loads the next (minutes), so it applies to everyone
 * and the chat is blocked until the new model is ready. Renders nothing when
 * the deployment has no model controller.
 */
export default function LlmSwitcher({ onStatusChange }) {
  const [status, setStatus] = useState(null);
  const [requestError, setRequestError] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const onStatusChangeRef = useRef(onStatusChange);

  useEffect(() => {
    onStatusChangeRef.current = onStatusChange;
  }, [onStatusChange]);

  const refresh = useCallback(async (signal) => {
    let next;
    try {
      next = await getLlmStatus(signal);
    } catch {
      // A failed poll must not hide the switching overlay: keep the last known status.
      return;
    }
    if (signal?.aborted) return;
    setStatus(next);
    onStatusChangeRef.current?.(next);
  }, []);

  const loading = status?.state === "loading";

  useEffect(() => {
    const controller = new AbortController();
    refresh(controller.signal);
    const timer = setInterval(
      () => refresh(controller.signal),
      loading ? POLL_LOADING_MS : POLL_IDLE_MS,
    );
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  }, [loading, refresh]);

  if (!status) return null;

  async function handleChange(event) {
    const id = event.target.value;
    if (!id || id === status.active) return;
    const label = status.models.find((model) => model.id === id)?.label ?? id;
    const confirmed = window.confirm(
      `Switch the LLM to ${label}?\n\nThis takes a few minutes, applies to everyone using ` +
        "this server, and chat is unavailable until the model has loaded.",
    );
    if (!confirmed) return;
    setSubmitting(true);
    setRequestError(null);
    try {
      const next = await selectLlm(id);
      setStatus(next);
      onStatusChangeRef.current?.(next);
    } catch (error) {
      setRequestError(error.message);
    } finally {
      setSubmitting(false);
    }
  }

  const target = status.models.find((model) => model.id === status.target);
  const active = status.models.find((model) => model.id === status.active);
  const errorMessage = status.state === "error" ? status.error : requestError;

  return (
    <div className="mb-3 px-1 text-sm text-gray-700 dark:text-gray-200">
      <label
        className="mb-1 block text-xs font-medium text-gray-500 dark:text-gray-400"
        htmlFor="llm-select"
      >
        Language model
      </label>
      <select
        id="llm-select"
        value={status.active ?? ""}
        disabled={loading || submitting}
        onChange={handleChange}
        className="w-full rounded-md border border-gray-200 bg-white px-2 py-1.5 text-xs disabled:opacity-60 dark:border-gray-700 dark:bg-gray-800"
      >
        {!status.active && <option value="">No model loaded</option>}
        {status.models.map((model) => (
          <option key={model.id} value={model.id}>
            {model.label}
          </option>
        ))}
      </select>
      {active && !loading && (
        <p className="mt-1 text-[11px] text-gray-400 dark:text-gray-500">{active.description}</p>
      )}
      {loading && (
        <p role="status" className="mt-1 text-[11px] text-amber-600 dark:text-amber-400">
          Loading {target?.label ?? "model"}… {formatElapsed(status.elapsed_seconds ?? 0)}
        </p>
      )}
      {errorMessage && (
        <p role="alert" className="mt-1 text-[11px] text-red-600 dark:text-red-400">
          {errorMessage}
        </p>
      )}
    </div>
  );
}
