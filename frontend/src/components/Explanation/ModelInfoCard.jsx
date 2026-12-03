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
        <div className="animate-pulse space-y-2 rounded-lg border border-gray-200 p-4 dark:border-gray-700">
          <div className="h-3 w-1/4 rounded bg-gray-200 dark:bg-gray-700" />
          <div className="h-16 rounded bg-gray-200 dark:bg-gray-700" />
        </div>
      );
    }

    if (data.error) {
      return (
        <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700 dark:border-red-800 dark:bg-red-950/40 dark:text-red-300">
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
    const modality = data.modality ?? data.model_used?.modality ?? "Unknown";
    const description = data.description ?? "";
    const trainingNotes = data.training_notes ?? data.trainingNotes ?? "";

    return (
      <div className="space-y-3 rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-900">
        <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
          Model Information
        </p>

        <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
          <div>
                <span className="text-gray-400 dark:text-gray-500">Name</span>
                <p className="font-medium text-gray-700 dark:text-gray-200">{modelName}</p>
          </div>
          <div>
                <span className="text-gray-400 dark:text-gray-500">Algorithm</span>
                <p className="font-medium text-gray-700 dark:text-gray-200">{algorithm}</p>
          </div>
          {data.dataset_name && (
            <div>
              <span className="text-gray-400 dark:text-gray-500">Dataset</span>
              <p className="font-medium text-gray-700 dark:text-gray-200">{data.dataset_name}</p>
            </div>
          )}
          <div>
                <span className="text-gray-400 dark:text-gray-500">Framework</span>
                <p className="font-medium text-gray-700 dark:text-gray-200">{framework}</p>
          </div>
          <div>
                <span className="text-gray-400 dark:text-gray-500">Modality</span>
                <p className="font-medium text-gray-700 dark:text-gray-200">{modality}</p>
          </div>
              <div>
                <span className="text-gray-400 dark:text-gray-500">Classes</span>
                <p className="line-clamp-3 [overflow-wrap:anywhere] font-medium text-gray-700 dark:text-gray-200">
                  {nClasses != null ? `${nClasses} (${formatList(classes)})` : "Unknown"}
                </p>
          </div>
          <div>
                <span className="text-gray-400 dark:text-gray-500">Features</span>
                <p className="font-medium text-gray-700 dark:text-gray-200">{formatCount(featureCount)}</p>
          </div>
          <div>
                <span className="text-gray-400 dark:text-gray-500">Model ID</span>
                <p className="font-mono text-[10px] font-medium text-gray-700 dark:text-gray-200">{modelId}</p>
          </div>
        </div>

        {description && (
          <div className="border-t border-gray-100 pt-2 text-xs text-gray-500 dark:border-gray-800 dark:text-gray-400">
            {description}
          </div>
        )}

        {trainingNotes && (
          <div className="border-t border-gray-100 pt-2 text-xs text-gray-500 dark:border-gray-800 dark:text-gray-400">
            <span className="text-gray-400 dark:text-gray-500">Training: </span>
            {trainingNotes}
          </div>
        )}

        {data.model_card && (
          <details className="border-t border-gray-100 pt-2 text-sm dark:border-gray-800">
            <summary className="cursor-pointer">Model card</summary>
            <pre className="my-2 max-h-64 overflow-auto whitespace-pre-wrap break-words text-xs">
              {data.model_card}{data.model_card_truncated ? "…" : ""}
            </pre>
            <a className="underline" href={`/api/models/${encodeURIComponent(modelId)}/card`} download="README.md">
              Download full model card
            </a>
          </details>
        )}

        {!description && !trainingNotes && !data.model_card && (
          <div className="border-t border-gray-100 pt-2 text-xs text-gray-400 dark:border-gray-800 dark:text-gray-500">
            No extra model notes were provided with this upload.
          </div>
        )}
      </div>
    );
  },
});

export default ModelInfoCardToolUI;
