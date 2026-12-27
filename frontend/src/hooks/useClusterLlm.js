import { useCallback, useEffect, useState } from "react";
import { getLlmStatus, selectLlm } from "../services/api";

const POLL_LOADING_MS = 3000;
const POLL_IDLE_MS = 30000;

/**
 * State of the cluster's model controller. It lives at app level because the chat must stay
 * blocked while a model loads, also when the settings window is closed. `status` stays null
 * when the deployment has no controller.
 */
export function useClusterLlm() {
  const [status, setStatus] = useState(null);
  const [requestError, setRequestError] = useState(null);
  const [submitting, setSubmitting] = useState(false);

  const refresh = useCallback(async (signal) => {
    let next;
    try {
      next = await getLlmStatus(signal);
    } catch {
      // A failed poll must not hide the switching overlay: keep the last known status.
      return;
    }
    if (!signal?.aborted) setStatus(next);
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

  const select = useCallback(async (id) => {
    setSubmitting(true);
    setRequestError(null);
    try {
      setStatus(await selectLlm(id));
    } catch (error) {
      setRequestError(error.message);
    } finally {
      setSubmitting(false);
    }
  }, []);

  return { status, loading, submitting, requestError, select };
}
