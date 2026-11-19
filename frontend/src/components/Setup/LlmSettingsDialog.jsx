import { useEffect, useState } from "react";
import { getSetupStatus } from "../../services/setupApi";
import LlmSetupForm from "./LlmSetupForm";

/** Dialog for changing the saved LLM connection after first-run setup. */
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
      <div className="flex max-h-[85vh] w-full max-w-lg flex-col rounded-xl bg-white shadow-xl dark:bg-gray-900">
        <div className="flex items-center justify-between border-b border-gray-100 px-5 py-4 dark:border-gray-800">
          <h2 className="text-sm font-bold text-gray-800 dark:text-gray-100">LLM connection</h2>
          <button
            type="button"
            onClick={onClose}
            className="text-lg leading-none text-gray-400 hover:text-gray-600 dark:text-gray-500 dark:hover:text-gray-200"
            aria-label="Close"
          >
            ×
          </button>
        </div>
        <div className="overflow-y-auto p-5">
          {error && <p className="text-xs text-red-600 dark:text-red-400">{error}</p>}
          {!error && !status && (
            <p className="text-xs text-gray-500 dark:text-gray-400">Loading settings...</p>
          )}
          {status && (
            <LlmSetupForm
              status={status}
              variant="modal"
              onCancel={onClose}
              onSaved={onClose}
            />
          )}
        </div>
      </div>
    </div>
  );
}
