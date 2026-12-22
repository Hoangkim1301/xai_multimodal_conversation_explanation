import { useEffect, useState } from "react";
import { getSetupStatus } from "../../services/setupApi";
import LlmSetupForm from "./LlmSetupForm";

/** Window for the LLM connection: opens by itself on first run, and from the sidebar. */
export default function LlmSettingsDialog({ onClose }) {
  const [status, setStatus] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    getSetupStatus()
      .then(setStatus)
      .catch((loadError) => setError(loadError.message));
  }, []);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4"
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="flex max-h-[85vh] w-full max-w-lg flex-col rounded-xl bg-card shadow-xl">
        <div className="flex items-center justify-between border-b border-border/50 px-5 py-4">
          <h2 className="text-sm font-bold text-foreground">
            {status && !status.configured ? "Connect a language model" : "LLM connection"}
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="text-lg leading-none text-muted-foreground/70 hover:text-gray-600 dark:hover:text-gray-200"
            aria-label="Close"
          >
            ×
          </button>
        </div>
        <div className="overflow-y-auto p-5">
          {error && <p className="text-xs text-red-600 dark:text-red-400">{error}</p>}
          {!error && !status && (
            <p className="text-xs text-muted-foreground">Loading settings...</p>
          )}
          {status && !status.configured && (
            <p className="mb-4 text-xs text-muted-foreground">
              Choose the server that runs the chat model. These settings are saved on the server,
              so you only enter them once.
            </p>
          )}
          {status && (
            <LlmSetupForm
              status={status}
              onCancel={onClose}
              onSaved={onClose}
            />
          )}
        </div>
      </div>
    </div>
  );
}
