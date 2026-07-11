import { makeAssistantToolUI } from "@assistant-ui/react";

function normalizeResult(result) {
  if (!result) return null;
  if (typeof result === "object") return result;

  if (typeof result === "string") {
    try {
      return JSON.parse(result);
    } catch {
      return { raw: result };
    }
  }

  return result;
}

function formatCount(value) {
  return value != null ? String(value) : "Unknown";
}

function formatList(value) {
  if (Array.isArray(value) && value.length > 0) {
    return value.join(", ");
  }

  return "None";
}

const ModelInfoCardToolUI = makeAssistantToolUI({
  toolName: "get_model_information",
  render: ({ result }) => {
    const data = normalizeResult(result);

    if (!data) {
      return (
        <div className="rounded-lg border border-gray-200 p-4 animate-pulse space-y-2">
          <div className="h-3 bg-gray-200 rounded w-1/4" />
          <div className="h-16 bg-gray-200 rounded" />
        </div>
      );
    }

    if (data.error) {
      return (
        <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
          {data.error}
        </div>
      );
    }

    const classes = data.classes ?? data.target_classes ?? [];
    const nClasses = data.n_classes ?? classes.length ?? null;
    const featureCount = data.feature_count ?? data.featureCount ?? null;
    const modelName = data.name ?? data.model_name ?? data.modelName ?? "Unknown";
    const algorithm = data.algorithm ?? data.model_type ?? "Unknown";
    const framework = data.framework ?? "Unknown";
    const modelId = data.model_id ?? data.modelId ?? "Unknown";
    const description = data.description ?? "";
    const trainingNotes = data.training_notes ?? data.trainingNotes ?? "";

    return (
      <div className="rounded-lg border border-gray-200 bg-white p-4 space-y-3">
        <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
          Model Information
        </p>

        <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
          <div>
            <span className="text-gray-400">Name</span>
            <p className="font-medium text-gray-700">{modelName}</p>
          </div>
          <div>
            <span className="text-gray-400">Algorithm</span>
            <p className="font-medium text-gray-700">{algorithm}</p>
          </div>
          <div>
            <span className="text-gray-400">Framework</span>
            <p className="font-medium text-gray-700">{framework}</p>
          </div>
              <div>
                <span className="text-gray-400">Classes</span>
                <p className="xai-line-clamp-3 font-medium text-gray-700">
                  {nClasses != null ? `${nClasses} (${formatList(classes)})` : "Unknown"}
                </p>
          </div>
          <div>
            <span className="text-gray-400">Features</span>
            <p className="font-medium text-gray-700">{formatCount(featureCount)}</p>
          </div>
          <div>
            <span className="text-gray-400">Model ID</span>
            <p className="font-medium text-gray-700 font-mono text-[10px]">{modelId}</p>
          </div>
        </div>

        {description && (
          <div className="text-xs text-gray-500 border-t border-gray-100 pt-2">
            {description}
          </div>
        )}

        {trainingNotes && (
          <div className="text-xs text-gray-500 border-t border-gray-100 pt-2">
            <span className="text-gray-400">Training: </span>
            {trainingNotes}
          </div>
        )}

        {!description && !trainingNotes && (
          <div className="text-xs text-gray-400 border-t border-gray-100 pt-2">
            No extra model notes were provided with this upload.
          </div>
        )}
      </div>
    );
  },
});

export default ModelInfoCardToolUI;
