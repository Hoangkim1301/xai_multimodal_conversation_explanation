import { useEffect, useState } from "react";
import { getFeatures, saveFeatures } from "../../services/setupApi";
import { Switch } from "../ui/switch";
import SettingRow from "./SettingRow";

const FEATURES = [
  ["genui_enabled", "Charts and tables", "The assistant can draw charts and tables in the chat."],
  [
    "genui_widgets_enabled",
    "Interactive widgets",
    "The assistant can write small interactive pages, shown in a sandbox.",
  ],
  ["memory_enabled", "Memory", "Keep notes across chats. They are shared by all chats."],
  ["subagents_enabled", "Subagents", "Hand long jobs to a helper agent. Uses more tokens."],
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

  async function apply() {
    setApplying(true);
    setError("");
    setMessage("");
    try {
      const next = await saveFeatures(Object.fromEntries(FEATURES.map(([k]) => [k, draft[k]])));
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
          <SettingRow key={key} label={label} description={description}>
            <Switch
              aria-label={label}
              checked={draft[key]}
              disabled={applying}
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
    </>
  );
}
