import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { getModelScope, setModelScope, subscribeToModelScope } from "../../lib/modelScope";
import { activateModel, deleteModel, listModels, renameModel } from "../../services/api";
import { describeScope, isModelOn, toggleModel } from "../../utils/modelScope";

function EditableName({ modelId, name, onRenamed }) {
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState(name);
  const inputRef = useRef(null);

  function handleStart() {
    setValue(name);
    setEditing(true);
  }

  useEffect(() => {
    if (editing) {
      inputRef.current?.select();
    }
  }, [editing]);

  async function handleSave() {
    const trimmed = value.trim();
    if (!trimmed || trimmed === name) {
      setEditing(false);
      setValue(name);
      return;
    }
    try {
      await renameModel(modelId, trimmed);
      onRenamed();
    } catch {
      setValue(name);
    }
    setEditing(false);
  }

  function handleKeyDown(e) {
    if (e.key === "Enter") {
      inputRef.current?.blur();
    } else if (e.key === "Escape") {
      setValue(name);
      setEditing(false);
    }
  }

  if (editing) {
    return (
      <input
        ref={inputRef}
        type="text"
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onBlur={handleSave}
        onKeyDown={handleKeyDown}
        className="w-full rounded border border-blue-300 bg-white px-1 py-0.5 text-xs font-semibold text-gray-800 focus:outline-none focus:ring-1 focus:ring-blue-400 dark:border-blue-600 dark:bg-gray-900 dark:text-gray-100"
      />
    );
  }

  return (
    <button
      onClick={handleStart}
      className="group inline-flex items-center gap-1"
    >
      <span className="max-w-[160px] truncate font-semibold text-gray-800 dark:text-gray-100">{name}</span>
      <span className="text-[10px] text-gray-300 transition-colors group-hover:text-blue-500 dark:text-gray-600">✎</span>
    </button>
  );
}

export default function ModelList({ refreshTrigger }) {
  const [data, setData] = useState({ models: [] });
  const [activating, setActivating] = useState(null);
  const [deleting, setDeleting] = useState(null);
  const scope = useSyncExternalStore(subscribeToModelScope, getModelScope);
  const allIds = data.models.map((model) => model.model_id);

  async function fetchModels() {
    try {
      const result = await listModels();
      setData(result);
    } catch {
      // Server may not be ready yet — fail silently
    }
  }

  useEffect(() => {
    fetchModels();
  }, [refreshTrigger]);

  async function handleActivate(modelId) {
    setActivating(modelId);
    try {
      await activateModel(modelId);
      await fetchModels();
    } catch (err) {
      console.error("Activate failed:", err);
    } finally {
      setActivating(null);
    }
  }

  async function handleDelete(modelId, modelName) {
    if (!window.confirm(`Delete "${modelName}"? This also removes the .pkl file from disk.`)) return;
    setDeleting(modelId);
    try {
      await deleteModel(modelId);
      await fetchModels();
    } catch (err) {
      console.error("Delete failed:", err);
    } finally {
      setDeleting(null);
    }
  }

  if (data.models.length === 0) {
    return (
      <p className="text-xs italic text-gray-400 dark:text-gray-500">No models uploaded yet.</p>
    );
  }

  const scopeButton =
    "rounded border border-gray-200 px-1.5 py-0.5 text-[10px] text-gray-500 transition-colors hover:border-blue-300 hover:text-blue-600 dark:border-gray-700 dark:text-gray-400";

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between gap-2 text-[11px] text-gray-500 dark:text-gray-400">
        <span title="Choose before the first message of a chat; the choice is fixed for that chat. With several models on, the agent still picks the matching one.">
          New chats: {describeScope(scope, allIds).toLowerCase()}
        </span>
        <span className="flex gap-1">
          <button onClick={() => setModelScope(null)} className={scopeButton}>
            All
          </button>
          <button onClick={() => setModelScope([])} className={scopeButton}>
            None
          </button>
        </span>
      </div>
      {data.models.map((model) => (
        <div
          key={model.model_id}
          className={`rounded-lg border border-gray-200 bg-white p-3 text-xs transition-colors dark:border-gray-700 dark:bg-gray-900 ${
            isModelOn(scope, model.model_id) ? "" : "opacity-50"
          }`}
        >
          <div className="flex items-start justify-between gap-2">
            <input
              type="checkbox"
              checked={isModelOn(scope, model.model_id)}
              onChange={() => setModelScope(toggleModel(scope, allIds, model.model_id))}
              title="Available to the agent"
              aria-label={`Make ${model.name} available to the agent`}
              className="mt-0.5 shrink-0 accent-blue-600"
            />
            <div className="min-w-0 flex-1">
              <EditableName
                modelId={model.model_id}
                name={model.name}
                onRenamed={fetchModels}
              />
              <p className="text-gray-500 dark:text-gray-400">
                {model.framework} · {model.model_type}
                {model.n_classes != null && ` · ${model.n_classes} classes`}
              </p>
              {model.feature_names.length > 0 && (
                <p className="truncate text-gray-400 dark:text-gray-500">
                  {model.feature_names.length} feature
                  {model.feature_names.length !== 1 ? "s" : ""}:{" "}
                  {model.feature_names.slice(0, 4).join(", ")}
                  {model.feature_names.length > 4 && "…"}
                </p>
              )}
            </div>
            <div className="shrink-0 flex items-center gap-1">
              <button
                onClick={() => handleDelete(model.model_id, model.name)}
                disabled={deleting === model.model_id}
                title="Delete model"
                className="rounded border border-gray-200 px-1.5 py-0.5 text-gray-400 transition-colors hover:border-red-300 hover:text-red-500 dark:border-gray-700 dark:text-gray-500 disabled:opacity-40"
              >
                {deleting === model.model_id ? "…" : "✕"}
              </button>
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}
