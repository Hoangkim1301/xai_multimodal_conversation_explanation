import { useEffect, useState } from "react";
import { getFeatures, saveFeatures } from "../../services/setupApi";
import { Switch } from "../ui/switch";
import EmbeddingModel from "./EmbeddingModel";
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
];

function SubSettings({ children }) {
  return <div className="mb-4 border-l-2 border-border pl-3">{children}</div>;
}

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

  async function apply() {
    setApplying(true);
    setError("");
    setMessage("");
    try {
      const values = Object.fromEntries(FEATURES.map(([k]) => [k, draft[k]]));
      // Only a switch the user moved is saved, so the environment value is not pinned.
      if (draft.rag_enabled === saved.rag_enabled) delete values.rag_enabled;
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
        {FEATURES.map(([key, label, description], index) => (
          <div key={key} className={index ? "pt-4" : undefined}>
            <SettingRow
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
                    (key === "rag_enabled" && !draft[key] && !draft.rag_available)
                }
                onCheckedChange={(checked) => {
                  setDraft({ ...draft, [key]: checked });
                  setMessage("");
                }}
              />
            </SettingRow>
            {/* A feature's own settings sit under its switch. */}
            {key === "rag_enabled" && saved.rag_enabled && (
              <SubSettings>
                <EmbeddingModel />
              </SubSettings>
            )}
          </div>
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
    </>
  );
}
