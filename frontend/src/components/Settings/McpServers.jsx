import { useState } from "react";
import { addMcpServer, removeMcpServer } from "../../services/setupApi";

const EMPTY = { name: "", url: "", token: "" };
const FIELDS = [
  ["name", "Name", "github", "text"],
  ["url", "URL", "https://example.com/mcp", "url"],
  ["token", "Token (optional)", "", "password"],
];

/** The MCP servers, with a form that adds one by URL. */
export default function McpServers({ servers = [], disabled, onChange }) {
  const [form, setForm] = useState(EMPTY);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");

  async function run(label, action) {
    setBusy(label);
    setError("");
    try {
      onChange(await action());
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
    if (await run("Connecting...", () => addMcpServer(form))) setForm(EMPTY);
  }

  return (
    <div className="mt-4 border-t border-border pt-4">
      <h3 className="text-sm font-medium">MCP servers</h3>
      <ul className="mt-2 space-y-1">
        {servers.map((server) => (
          <li key={server.name} className="flex items-center justify-between gap-3 text-xs">
            <span>{server.name}</span>
            {server.transport === "http" ? (
              <button
                type="button"
                disabled={disabled || Boolean(busy)}
                onClick={() => run("Removing...", () => removeMcpServer(server.name))}
                className="text-red-600 hover:underline disabled:opacity-50 dark:text-red-400"
              >
                Remove
              </button>
            ) : (
              <span className="text-muted-foreground">runs a command, set in mcp.json</span>
            )}
          </li>
        ))}
      </ul>
      <form onSubmit={add} className="mt-3 space-y-2">
        {FIELDS.map(([key, label, placeholder, type]) => (
          <label key={key} className="block text-xs text-muted-foreground">
            {label}
            <input
              type={type}
              value={form[key]}
              placeholder={placeholder}
              required={key !== "token"}
              pattern={key === "name" ? "[A-Za-z0-9_\\-]{1,32}" : undefined}
              title={key === "name" ? "Letters, digits, - and _ only" : undefined}
              autoComplete="off"
              onChange={(event) => setForm({ ...form, [key]: event.target.value })}
              className="mt-1 w-full rounded-lg border border-input bg-background px-3 py-2 text-xs text-foreground"
            />
          </label>
        ))}
        <p className="text-xs text-muted-foreground">
          Add only servers you trust: the assistant sends them parts of your chat.
        </p>
        {error && <p className="text-xs text-red-600 dark:text-red-400">{error}</p>}
        <div className="flex items-center justify-end gap-3">
          <span role="status" className="text-xs text-muted-foreground">
            {busy}
          </span>
          <button
            type="submit"
            disabled={disabled || Boolean(busy)}
            className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-700 disabled:opacity-50"
          >
            Add server
          </button>
        </div>
      </form>
    </div>
  );
}
