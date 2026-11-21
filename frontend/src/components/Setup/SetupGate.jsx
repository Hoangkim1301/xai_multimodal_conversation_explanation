import { useCallback, useEffect, useState } from "react";
import { getSetupStatus } from "../../services/setupApi";
import LlmSetupForm from "./LlmSetupForm";

/**
 * Shows the LLM setup page until the backend reports a configured connection, then renders the app.
 * The chat runtime is only mounted (as children) after setup, so it never starts without a model.
 */
export default function SetupGate({ children }) {
  const [phase, setPhase] = useState("loading");
  const [status, setStatus] = useState(null);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    setPhase("loading");
    setError("");
    try {
      const next = await getSetupStatus();
      setStatus(next);
      setPhase(next.configured ? "ready" : "setup");
    } catch (loadError) {
      setError(loadError.message);
      setPhase("error");
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  // The backend can take a few seconds to start after the page loads, so retry on its own.
  useEffect(() => {
    if (phase !== "error") return undefined;
    const timer = setTimeout(load, 3000);
    return () => clearTimeout(timer);
  }, [phase, load]);

  if (phase === "ready") {
    return children;
  }

  if (phase === "setup") {
    return <LlmSetupForm status={status} variant="page" onSaved={load} />;
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-gray-50 p-4 dark:bg-gray-950">
      <div className="max-w-md space-y-3 text-center">
        {phase === "loading" ? (
          <p className="text-sm text-gray-500 dark:text-gray-400">Checking the server...</p>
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
