import { useEffect, useState } from "react";
import { activateModel, deleteModel, listModels } from "../../services/api";

export default function ModelList({ refreshTrigger }) {
  const [data, setData] = useState({ active_model_id: null, models: [] });
  const [activating, setActivating] = useState(null);
  const [deleting, setDeleting] = useState(null);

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
      <p className="text-xs text-gray-400 italic">No models uploaded yet.</p>
    );
  }

  return (
    <div className="space-y-2">
      {data.models.map((model) => (
        <div
          key={model.model_id}
          className={`rounded-lg border p-3 text-xs transition-colors ${
            model.is_active
              ? "border-blue-300 bg-blue-50"
              : "border-gray-200 bg-white"
          }`}
        >
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <p className="font-semibold text-gray-800 truncate">{model.name}</p>
              <p className="text-gray-500">
                {model.framework} · {model.model_type}
                {model.n_classes != null && ` · ${model.n_classes} classes`}
              </p>
              {model.feature_names.length > 0 && (
                <p className="text-gray-400 truncate">
                  {model.feature_names.length} feature
                  {model.feature_names.length !== 1 ? "s" : ""}:{" "}
                  {model.feature_names.slice(0, 4).join(", ")}
                  {model.feature_names.length > 4 && "…"}
                </p>
              )}
            </div>
            <div className="shrink-0 flex items-center gap-1">
              {model.is_active ? (
                <span className="inline-block rounded-full bg-blue-600 px-2 py-0.5 text-white text-xs font-medium">
                  Active
                </span>
              ) : (
                <button
                  onClick={() => handleActivate(model.model_id)}
                  disabled={activating === model.model_id}
                  className="rounded border border-gray-300 px-2 py-0.5 text-gray-600 hover:border-blue-400 hover:text-blue-600 disabled:opacity-40 transition-colors"
                >
                  {activating === model.model_id ? "…" : "Use"}
                </button>
              )}
              <button
                onClick={() => handleDelete(model.model_id, model.name)}
                disabled={deleting === model.model_id}
                title="Delete model"
                className="rounded border border-gray-200 px-1.5 py-0.5 text-gray-400 hover:border-red-300 hover:text-red-500 disabled:opacity-40 transition-colors"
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
