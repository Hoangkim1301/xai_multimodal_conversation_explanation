import { useEffect, useState } from "react";
import LlmSwitcher from "../Chat/LlmSwitcher";
import LlmSetupForm from "../Setup/LlmSetupForm";
import ModelOptions from "./ModelOptions";
import { getSetupStatus } from "../../services/setupApi";

/** "Connection" tab: the LLM server and, on a cluster, the model loaded on it. */
export default function ConnectionPanel({ cluster, onClose }) {
  const [status, setStatus] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    getSetupStatus()
      .then(setStatus)
      .catch((loadError) => setError(loadError.message));
  }, []);

  return (
    <>
      <LlmSwitcher cluster={cluster} />
      {error && <p className="text-xs text-red-600 dark:text-red-400">{error}</p>}
      {!error && !status && <p className="text-xs text-muted-foreground">Loading settings...</p>}
      {status && !status.configured && (
        <p className="mb-4 text-xs text-muted-foreground">
          Choose the server that runs the chat model. These settings are saved on the server,
          so you only enter them once.
        </p>
      )}
      {status && <LlmSetupForm status={status} onCancel={onClose} onSaved={onClose} />}
      {status?.configured && <ModelOptions />}
    </>
  );
}
