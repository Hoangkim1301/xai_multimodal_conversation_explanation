import { useEffect, useState } from "react";
import { getEmbedding, saveEmbedding } from "../../services/setupApi";

const MODES = [
  ["llm", "Same server as the chat model"],
  ["custom", "Another server"],
  ["none", "No embedding model (keyword search only)"],
];
const INPUT =
  "mt-1 w-full rounded-lg border border-input bg-background px-3 py-2 text-xs text-foreground";

/** Which model turns documents into vectors for document search. */
export default function EmbeddingModel() {
  const [form, setForm] = useState(null);
  const [keySaved, setKeySaved] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  function show(saved) {
    const { mode, model, base_url, api_key_set } = saved;
    setForm({ mode, model: model || "bge-m3", base_url, api_key: "" });
    setKeySaved(api_key_set);
  }

  useEffect(() => {
    getEmbedding()
      .then(show)
      .catch((loadError) => setError(loadError.message));
  }, []);

  function change(key, value) {
    setForm({ ...form, [key]: value });
    setMessage("");
  }

  async function save(event) {
    event.preventDefault();
    setBusy(true);
    setError("");
    setMessage("");
    try {
      show(await saveEmbedding(form));
      setMessage("Saved.");
    } catch (saveError) {
      setError(saveError.message);
    } finally {
      setBusy(false);
    }
  }

  if (!form) {
    return error ? <p className="mt-4 text-xs text-red-600 dark:text-red-400">{error}</p> : null;
  }

  return (
    <form onSubmit={save} className="mt-4 space-y-2 border-t border-border pt-4">
      <h3 className="text-sm font-medium">Embedding model for document search</h3>
      <label className="block text-xs text-muted-foreground">
        Where it runs
        <select
          value={form.mode}
          onChange={(event) => change("mode", event.target.value)}
          className={INPUT}
        >
          {MODES.map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
      </label>
      {form.mode === "custom" && (
        <>
          <label className="block text-xs text-muted-foreground">
            Server URL
            <input
              type="url"
              required
              value={form.base_url}
              placeholder="https://example.com/v1"
              onChange={(event) => change("base_url", event.target.value)}
              className={INPUT}
            />
          </label>
          <label className="block text-xs text-muted-foreground">
            API key (optional)
            <input
              type="password"
              value={form.api_key}
              placeholder={keySaved ? "Saved. Leave blank to keep it." : ""}
              autoComplete="off"
              onChange={(event) => change("api_key", event.target.value)}
              className={INPUT}
            />
          </label>
        </>
      )}
      {form.mode !== "none" && (
        <label className="block text-xs text-muted-foreground">
          Model name
          <input
            type="text"
            required
            value={form.model}
            onChange={(event) => change("model", event.target.value)}
            className={INPUT}
          />
        </label>
      )}
      {error && <p className="text-xs text-red-600 dark:text-red-400">{error}</p>}
      <div className="flex items-center justify-end gap-3">
        <span role="status" className="text-xs text-muted-foreground">
          {busy ? "Checking the model..." : message}
        </span>
        <button
          type="submit"
          disabled={busy}
          className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-700 disabled:opacity-50"
        >
          Save model
        </button>
      </div>
    </form>
  );
}
