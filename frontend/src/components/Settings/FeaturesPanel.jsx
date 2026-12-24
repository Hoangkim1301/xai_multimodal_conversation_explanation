import { useEffect, useState } from "react";
import { getFeatures, saveFeatures } from "../../services/setupApi";
import { Switch } from "../ui/switch";
import EmbeddingModel from "./EmbeddingModel";
import McpServers from "./McpServers";
import SettingRow from "./SettingRow";

const FEATURES = [
  ["rag_enabled", "Document search (RAG)", "Upload documents and ask about them."],
  ["genui_enabled", "Charts and tables", "The assistant can draw charts and tables in the chat."],
  [
    "genui_widgets_enabled",
    "Interactive widgets",
    "The assistant can write small interactive pages, shown in a sandbox.",
  ],
  ["memory_enabled", "Memory", "Keep notes across chats. They are shared by all chats."],
  ["subagents_enabled", "Subagents", "Hand long jobs to a helper agent. Uses more tokens."],
  ["mcp_enabled", "MCP tools", "Use the tools of your MCP servers. Add a server below first."],
];

/** "Features" tab. The agent reads these when it starts, so changes are applied together. */
export default function FeaturesPanel() {
  const [saved, setSaved] = useState(null);
  const [draft, setDraft] = useState(null);
  const [applying, setApplying] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  function show(next) {
    setSaved(next);
    setDraft(next);
  }

  useEffect(() => {
    getFeatures()
      .then(show)
      .catch((loadError) => setError(loadError.message));
  }, []);

  const changed = draft && FEATURES.some(([key]) => draft[key] !== saved[key]);

  // Adding or removing a server is saved at once; switches not yet applied stay as they are.
  function serversChanged({ mcp_servers, mcp_enabled }) {
    setSaved((current) => ({ ...current, mcp_servers, mcp_enabled }));
    setDraft((current) => ({ ...current, mcp_servers }));
  }

  async function apply() {
    setApplying(true);
    setError("");
    setMessage("");
    try {
      const values = Object.fromEntries(FEATURES.map(([k]) => [k, draft[k]]));
      // Only a switch the user moved is saved, so the environment value is not pinned.
      for (const key of ["mcp_enabled", "rag_enabled"]) {
        if (draft[key] === saved[key]) delete values[key];
      }
      const next = await saveFeatures(values);
      show(next);
      setMessage(next.automatic_restart ? "Applied." : "Saved. Restart the app to apply.");
    } catch (saveError) {
      setError(saveError.message);
    } finally {
      setApplying(false);
    }
  }

  if (!draft) {
    return <p className="text-xs text-muted-foreground">{error || "Loading features..."}</p>;
  }

  return (
    <>
      <div className="divide-y divide-border">
        {FEATURES.map(([key, label, description]) => (
          <SettingRow
            key={key}
            label={label}
            description={
              key === "rag_enabled" && !draft.rag_available
                ? "Needs its database: install with docker/compose.rag.yaml."
                : description
            }
          >
            <Switch
              aria-label={label}
              checked={Boolean(draft[key])}
              disabled={
                applying ||
                (key === "mcp_enabled" && !draft[key] && !draft.mcp_servers?.length) ||
                (key === "rag_enabled" && !draft[key] && !draft.rag_available)
              }
              onCheckedChange={(checked) => {
                setDraft({ ...draft, [key]: checked });
                setMessage("");
              }}
            />
          </SettingRow>
        ))}
      </div>
      <p className="mt-4 text-xs text-muted-foreground">
        Applying restarts the agent. A reply that is being written will stop.
      </p>
      {error && <p className="mt-2 text-xs text-red-600 dark:text-red-400">{error}</p>}
      <div className="mt-3 flex items-center justify-end gap-3">
        <span role="status" className="text-xs text-muted-foreground">
          {applying ? "Restarting the agent..." : message}
        </span>
        <button
          type="button"
          onClick={apply}
          disabled={!changed || applying}
          className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-700 disabled:opacity-50"
        >
          Apply
        </button>
      </div>
      {saved.rag_enabled && <EmbeddingModel />}
      <McpServers servers={draft.mcp_servers} disabled={applying} onChange={serversChanged} />
    </>
  );
}
