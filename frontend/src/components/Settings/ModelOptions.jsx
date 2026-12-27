import { useEffect, useState } from "react";
import { getPreferences, savePreferences } from "../../services/setupApi";
import { Switch } from "../ui/switch";
import SettingRow from "./SettingRow";

/** How the chat model is used. Each control saves as soon as it is changed. */
export default function ModelOptions() {
  const [preferences, setPreferences] = useState(null);
  const [windowText, setWindowText] = useState("");
  const [error, setError] = useState("");

  function show(next) {
    setPreferences(next);
    setWindowText(String(next.llm_context_window));
    setError("");
  }

  useEffect(() => {
    getPreferences()
      .then(show)
      .catch((loadError) => setError(loadError.message));
  }, []);

  function save(changes) {
    savePreferences(changes)
      .then(show)
      .catch((saveError) => setError(saveError.message));
  }

  function saveWindow() {
    const value = windowText.trim();
    if (value && value !== String(preferences.llm_context_window)) {
      save({ llm_context_window: value });
    } else {
      show(preferences);
    }
  }

  return (
    <section className="mt-6 border-t border-border pt-4">
      <h4 className="mb-2 text-xs font-semibold text-foreground">Model options</h4>
      {error && <p className="mb-2 text-xs text-red-600 dark:text-red-400">{error}</p>}
      {preferences && (
        <div className="divide-y divide-border">
          <SettingRow
            label="Send images to the model"
            description="Turn off if your model only reads text."
          >
            <Switch
              aria-label="Send images to the model"
              checked={preferences.llm_vision}
              onCheckedChange={(checked) => save({ llm_vision: checked })}
            />
          </SettingRow>
          <SettingRow
            label="Context window"
            description="Tokens your model accepts, such as 32000 or 256k. Used by the usage ring."
          >
            <input
              aria-label="Context window"
              value={windowText}
              onChange={(event) => setWindowText(event.target.value)}
              onBlur={saveWindow}
              onKeyDown={(event) => event.key === "Enter" && saveWindow()}
              className="w-24 rounded-lg border border-border bg-card px-2 py-1.5 text-right text-xs text-foreground"
            />
          </SettingRow>
        </div>
      )}
    </section>
  );
}
