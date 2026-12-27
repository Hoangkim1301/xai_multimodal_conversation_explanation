import { useEffect, useState } from "react";
import LlmSwitcher from "../Chat/LlmSwitcher";
import LlmSetupForm from "../Setup/LlmSetupForm";
import McpServers from "./McpServers";
import ModelOptions from "./ModelOptions";
import { getSetupStatus } from "../../services/setupApi";

/** "Connections" tab: the LLM server (and on a cluster its loaded model) and the MCP servers. */
export default function ConnectionPanel({ cluster, onClose }) {
  const [status, setStatus] = useState(null);
  const [editing, setEditing] = useState(false);
  const [error, setError] = useState("");

  function load() {
    getSetupStatus()
      .then(setStatus)
      .catch((loadError) => setError(loadError.message));
  }

  useEffect(load, []);

  function saved() {
    setEditing(false);
    load();
  }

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
      {status && !status.configured && (
        <LlmSetupForm status={status} onCancel={onClose} onSaved={onClose} />
      )}
      {status?.configured && (
        <>
          <h3 className="mb-2 text-sm text-foreground">LLM server</h3>
          {editing ? (
            <div className="rounded-lg border border-border p-3">
              <LlmSetupForm status={status} onCancel={() => setEditing(false)} onSaved={saved} />
            </div>
          ) : (
            <div className="flex items-center justify-between gap-3 rounded-lg border border-border px-3 py-2">
              <div className="min-w-0">
                <p className="truncate text-sm font-medium text-foreground">{status.agent_model}</p>
                <p className="truncate text-xs text-muted-foreground">
                  {status.base_url}
                  {status.api_key_set ? " · API key saved" : ""}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setEditing(true)}
                className="text-xs font-medium text-blue-600 hover:underline dark:text-blue-400"
              >
                Edit
              </button>
            </div>
          )}
          <ModelOptions />
          <McpServers />
        </>
      )}
    </>
  );
}
