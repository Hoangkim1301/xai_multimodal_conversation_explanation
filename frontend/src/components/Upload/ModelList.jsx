import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { Pencil, Trash2 } from "lucide-react";
import { getModelScope, setModelScope, subscribeToModelScope } from "../../lib/modelScope";
import { deleteModel, listModels, renameModel } from "../../services/api";
import { onModelsChanged } from "../../lib/modelsChanged";
import { filterModels, setModelsOn } from "../../utils/modelList";
import { describeScope, isModelOn } from "../../utils/modelScope";
import LoadSamplesButton from "../Samples/LoadSamplesButton";
import { Switch } from "../ui/switch";

const MODALITIES = [
  { value: "all", label: "All types" },
  { value: "tabular", label: "Tabular" },
  { value: "text", label: "Text" },
  { value: "image", label: "Image" },
];

const iconButton =
  "rounded-md p-1 text-muted-foreground/60 transition-colors hover:bg-muted disabled:opacity-40";
const bulkButton =
  "rounded-md border border-border px-2 py-1 text-xs text-foreground hover:bg-muted disabled:opacity-40";

function ModelName({ model, onRenamed, onError }) {
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState(model.name);
  const inputRef = useRef(null);
  const cancelled = useRef(false);

  useEffect(() => {
    if (editing) inputRef.current?.select();
  }, [editing]);

  async function save() {
    setEditing(false);
    const trimmed = value.trim();
    if (cancelled.current || !trimmed || trimmed === model.name) return;
    try {
      await renameModel(model.model_id, trimmed);
      onRenamed();
    } catch (renameError) {
      onError(renameError.message);
    }
  }

  if (editing) {
    return (
      <input
        ref={inputRef}
        aria-label={`New name for ${model.name}`}
        // Tells the settings window that Escape belongs to this field.
        data-keeps-escape
        value={value}
        onChange={(event) => setValue(event.target.value)}
        onBlur={save}
        onKeyDown={(event) => {
          if (event.key === "Escape") cancelled.current = true;
          if (event.key === "Enter" || event.key === "Escape") event.currentTarget.blur();
        }}
        className="w-full rounded-sm border border-blue-300 bg-card px-1 text-sm text-foreground focus:outline-hidden dark:border-blue-600"
      />
    );
  }

  return (
    <button
      type="button"
      title="Rename"
      onClick={() => {
        cancelled.current = false;
        setValue(model.name);
        setEditing(true);
      }}
      className="group flex max-w-full items-center gap-1.5 text-left"
    >
      <span className="truncate text-sm font-medium text-foreground">{model.name}</span>
      <Pencil
        aria-hidden="true"
        className="size-3 shrink-0 text-muted-foreground/30 group-hover:text-blue-500"
      />
    </button>
  );
}

/** The uploaded models: find them, choose which ones the agent may use, delete them. */
export default function ModelList({ refreshTrigger }) {
  const [models, setModels] = useState(null);
  const [query, setQuery] = useState("");
  const [modality, setModality] = useState("all");
  const [selected, setSelected] = useState(() => new Set());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const scope = useSyncExternalStore(subscribeToModelScope, getModelScope);

  async function fetchModels() {
    try {
      setModels((await listModels()).models);
    } catch (loadError) {
      setError(loadError.message);
    }
  }

  useEffect(() => {
    fetchModels();
  }, [refreshTrigger]);

  useEffect(() => onModelsChanged(fetchModels), []);

  if (!models) {
    return <p className="text-xs text-muted-foreground">{error || "Loading models..."}</p>;
  }
  if (models.length === 0) {
    return (
      <div className="flex flex-col items-center gap-3 py-4">
        <p className="text-xs italic text-muted-foreground/70">No models uploaded yet.</p>
        <LoadSamplesButton />
      </div>
    );
  }

  const allIds = models.map((model) => model.model_id);
  const shown = filterModels(models, query, modality);
  // A bulk action only touches selected models that are on screen.
  const chosen = shown.filter((model) => selected.has(model.model_id));
  const chosenIds = chosen.map((model) => model.model_id);
  const allChosen = shown.length > 0 && chosen.length === shown.length;

  function toggleSelected(id) {
    const next = new Set(selected);
    if (!next.delete(id)) next.add(id);
    setSelected(next);
  }

  function switchModels(ids, on) {
    setModelScope(setModelsOn(scope, allIds, ids, on));
  }

  async function remove(targets) {
    const what = targets.length === 1 ? `"${targets[0].name}"` : `${targets.length} models`;
    if (!window.confirm(`Delete ${what}? This also removes the files from disk.`)) return;
    setBusy(true);
    setError("");
    const failed = [];
    const deleted = new Set();
    // One at a time: every delete rewrites the same model registry file.
    for (const model of targets) {
      try {
        await deleteModel(model.model_id);
        deleted.add(model.model_id);
      } catch {
        failed.push(model.name);
      }
    }
    if (failed.length > 0) setError(`Could not delete: ${failed.join(", ")}.`);
    // With only switched-on models left, the scope is "all" again, so later uploads are on.
    const left = allIds.filter((id) => !deleted.has(id));
    setModelScope(setModelsOn(getModelScope(), left, [], true));
    setSelected(new Set());
    await fetchModels();
    setBusy(false);
  }

  return (
    <div className="space-y-2">
      <div className="flex gap-2">
        <input
          type="search"
          aria-label="Search models"
          placeholder="Search by name or dataset"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          className="min-w-0 flex-1 rounded-lg border border-border bg-card px-3 py-1.5 text-xs text-foreground"
        />
        <select
          aria-label="Model type"
          value={modality}
          onChange={(event) => setModality(event.target.value)}
          className="rounded-lg border border-border bg-card px-2 py-1.5 text-xs text-foreground"
        >
          {MODALITIES.map((item) => (
            <option key={item.value} value={item.value}>
              {item.label}
            </option>
          ))}
        </select>
      </div>

      <div className="flex min-h-8 flex-wrap items-center justify-between gap-2 px-2 text-xs text-muted-foreground">
        <label className="flex items-center gap-2">
          <input
            type="checkbox"
            checked={allChosen}
            disabled={shown.length === 0}
            onChange={() =>
              setSelected(new Set(allChosen ? [] : shown.map((model) => model.model_id)))
            }
            className="accent-blue-600"
          />
          {chosen.length > 0 ? `${chosen.length} selected` : "Select all"}
        </label>
        {chosen.length > 0 ? (
          <span className="flex gap-1">
            <button type="button" className={bulkButton} onClick={() => switchModels(chosenIds, true)}>
              Turn on
            </button>
            <button type="button" className={bulkButton} onClick={() => switchModels(chosenIds, false)}>
              Turn off
            </button>
            <button
              type="button"
              className={`${bulkButton} hover:text-red-500`}
              disabled={busy}
              onClick={() => remove(chosen)}
            >
              Delete
            </button>
          </span>
        ) : (
          <span title="Set before the first message of a chat; it is then fixed for that chat.">
            New chats: {describeScope(scope, allIds).toLowerCase()}
          </span>
        )}
      </div>

      {error && <p className="text-xs text-red-600 dark:text-red-400">{error}</p>}

      <ul className="divide-y divide-border rounded-lg border border-border">
        {shown.map((model) => (
          <li key={model.model_id} className="flex items-center gap-2 px-2 py-1.5">
            <input
              type="checkbox"
              aria-label={`Select ${model.name}`}
              checked={selected.has(model.model_id)}
              onChange={() => toggleSelected(model.model_id)}
              className="shrink-0 accent-blue-600"
            />
            <div className="min-w-0 flex-1">
              <ModelName model={model} onRenamed={fetchModels} onError={setError} />
              <p className="truncate text-xs text-muted-foreground">
                {[
                  model.modality,
                  model.model_type,
                  model.n_classes != null && `${model.n_classes} classes`,
                  model.dataset_name,
                ]
                  .filter(Boolean)
                  .join(" · ")}
              </p>
            </div>
            <Switch
              aria-label={`Let the agent use ${model.name}`}
              checked={isModelOn(scope, model.model_id)}
              onCheckedChange={(on) => switchModels([model.model_id], on)}
            />
            <button
              type="button"
              aria-label={`Delete ${model.name}`}
              disabled={busy}
              onClick={() => remove([model])}
              className={`${iconButton} hover:text-red-500`}
            >
              <Trash2 aria-hidden="true" className="size-3.5" />
            </button>
          </li>
        ))}
        {shown.length === 0 && (
          <li className="px-3 py-3 text-xs text-muted-foreground">No model matches.</li>
        )}
      </ul>
    </div>
  );
}
