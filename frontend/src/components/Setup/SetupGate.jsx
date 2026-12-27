import { useCallback, useEffect, useMemo, useState } from "react";
import { getSetupStatus, onLlmSetupSaved } from "../../services/setupApi";
import { SetupContext } from "./setupContext";

/**
 * Renders the app once the backend answers, and tells it whether an LLM connection is saved.
 * Until then the app is shown but locked (see App.jsx), with the setup window over it.
 */
export default function SetupGate({ children }) {
  const [status, setStatus] = useState(null);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    setError("");
    try {
      setStatus(await getSetupStatus());
    } catch (loadError) {
      setError(loadError.message);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  // Also covers "Save anyway", where the window stays open on a warning.
  useEffect(() => onLlmSetupSaved(load), [load]);

  // The backend can take a few seconds to start after the page loads, so retry on its own.
  useEffect(() => {
    if (!error) return undefined;
    const timer = setTimeout(load, 3000);
    return () => clearTimeout(timer);
  }, [error, load]);

  const setup = useMemo(() => ({ configured: Boolean(status?.configured) }), [status]);

  if (status) {
    return <SetupContext.Provider value={setup}>{children}</SetupContext.Provider>;
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-muted p-4">
      <div className="max-w-md space-y-3 text-center">
        {!error ? (
          <p className="text-sm text-muted-foreground">Checking the server...</p>
        ) : (
          <>
            <p className="text-sm text-red-600 dark:text-red-400">
              The app could not reach its server: {error}
            </p>
            <button
              type="button"
              onClick={load}
              className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700"
            >
              Try again
            </button>
          </>
        )}
      </div>
    </div>
  );
}
