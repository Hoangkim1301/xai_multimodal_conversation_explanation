import { useEffect, useState } from "react";
import {
  addMcpServer,
  getFeatures,
  removeMcpServer,
  saveFeatures,
} from "../../services/setupApi";
import { Switch } from "../ui/switch";
import SettingRow from "./SettingRow";

const EMPTY = { name: "", url: "", token: "" };
const FIELDS = [
  ["name", "Name", "Name", "text"],
  ["url", "URL", "https://example.com/mcp", "url"],
  ["token", "Token (optional)", "Token (optional)", "password"],
];

/** The MCP servers: a switch, the list, and a form that adds one by URL. Saved at once. */
export default function McpServers() {
  const [features, setFeatures] = useState(null);
  const [form, setForm] = useState(EMPTY);
  const [adding, setAdding] = useState(false);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  useEffect(() => {
    getFeatures()
      .then(setFeatures)
      .catch((loadError) => setError(loadError.message));
  }, []);

  async function run(label, action) {
    setBusy(label);
    setError("");
    setMessage("");
    try {
      const next = await action();
      setFeatures(next);
      if (!next.automatic_restart) setMessage("Saved. Restart the app to apply.");
      return true;
    } catch (actionError) {
      setError(actionError.message);
      return false;
    } finally {
      setBusy("");
    }
  }

  async function add(event) {
    event.preventDefault();
    if (await run("Connecting...", () => addMcpServer(form))) close();
  }

  function close() {
    setForm(EMPTY);
    setAdding(false);
    setError("");
  }

  if (!features) {
    return error ? <p className="text-xs text-red-600 dark:text-red-400">{error}</p> : null;
  }

  const servers = features.mcp_servers;
  const disabled = Boolean(busy);

  return (
    <section className="mt-6 space-y-2 border-t border-border pt-4">
      <SettingRow
        label="MCP servers"
        description="Let the assistant use the tools of these servers."
      >
        <Switch
          aria-label="MCP servers"
          checked={Boolean(features.mcp_enabled)}
          disabled={disabled || (!features.mcp_enabled && servers.length === 0)}
          onCheckedChange={(checked) =>
            run("Saving...", () => saveFeatures({ mcp_enabled: checked }))
          }
        />
      </SettingRow>
      {servers.length === 0 ? (
        <p className="text-xs text-muted-foreground">No servers yet. Add one to switch this on.</p>
      ) : (
        <ul className="divide-y divide-border rounded-lg border border-border">
          {servers.map((server) => (
            <li key={server.name} className="flex items-center justify-between gap-3 px-3 py-2">
              <div className="min-w-0">
                <p className="truncate text-sm font-medium text-foreground">{server.name}</p>
                <p className="text-xs text-muted-foreground">
                  {server.transport === "http" ? "URL" : "Local command, set in mcp.json"}
                </p>
              </div>
              {server.transport === "http" && (
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => run("Removing...", () => removeMcpServer(server.name))}
                  className="text-xs text-red-600 hover:underline disabled:opacity-50 dark:text-red-400"
                >
                  Remove
                </button>
              )}
            </li>
          ))}
        </ul>
      )}
      {adding ? (
        <form onSubmit={add} className="space-y-2 rounded-lg border border-border p-3">
          <div className="grid gap-2 sm:grid-cols-[1fr_2fr]">
            {FIELDS.map(([key, label, placeholder, type]) => (
              <input
                key={key}
                aria-label={label}
                type={type}
                value={form[key]}
                placeholder={placeholder}
                required={key !== "token"}
                pattern={key === "name" ? "[A-Za-z0-9_\\-]{1,32}" : undefined}
                title={key === "name" ? "Letters, digits, - and _ only" : undefined}
                autoComplete="off"
                onChange={(event) => setForm({ ...form, [key]: event.target.value })}
                className={`w-full rounded-lg border border-input bg-background px-3 py-1.5 text-xs text-foreground ${key === "token" ? "sm:col-span-2" : ""}`}
              />
            ))}
          </div>
          <p className="text-xs text-muted-foreground">
            Add only servers you trust: the assistant sends them parts of your chat.
          </p>
          <div className="flex items-center justify-end gap-3">
            <button
              type="button"
              disabled={Boolean(busy)}
              onClick={close}
              className="text-xs text-muted-foreground hover:underline disabled:opacity-50"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={disabled}
              className="rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-700 disabled:opacity-50"
            >
              Add
            </button>
          </div>
        </form>
      ) : (
        <button
          type="button"
          disabled={disabled}
          onClick={() => setAdding(true)}
          className="text-xs font-medium text-blue-600 hover:underline disabled:opacity-50 dark:text-blue-400"
        >
          + Add server
        </button>
      )}
      {error && <p className="text-xs text-red-600 dark:text-red-400">{error}</p>}
      <p role="status" className="text-xs text-muted-foreground">
        {busy || message}
      </p>
    </section>
  );
}
