import { makeAssistantToolUI } from "@assistant-ui/react";

const ModelInfoCardToolUI = makeAssistantToolUI({
  toolName: "get_model_information",
  render: ({ result }) => {
    if (!result) {
      return (
        <div className="rounded-lg border border-gray-200 p-4 animate-pulse space-y-2">
          <div className="h-3 bg-gray-200 rounded w-1/4" />
          <div className="h-16 bg-gray-200 rounded" />
        </div>
      );
    }

    if (result.error) {
      return (
        <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
          {result.error}
        </div>
      );
    }

    return (
      <div className="rounded-lg border border-gray-200 bg-white p-4 space-y-3">
        <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
          Model Information
        </p>

        <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
          <div>
            <span className="text-gray-400">Name</span>
            <p className="font-medium text-gray-700">{result.name || "—"}</p>
          </div>
          <div>
            <span className="text-gray-400">Algorithm</span>
            <p className="font-medium text-gray-700">{result.algorithm || "—"}</p>
          </div>
          <div>
            <span className="text-gray-400">Framework</span>
            <p className="font-medium text-gray-700">{result.framework || "—"}</p>
          </div>
          <div>
            <span className="text-gray-400">Classes</span>
            <p className="font-medium text-gray-700">
              {result.n_classes != null ? `${result.n_classes} (${(result.classes || []).join(", ")})` : "—"}
            </p>
          </div>
          <div>
            <span className="text-gray-400">Features</span>
            <p className="font-medium text-gray-700">{result.feature_count ?? "—"}</p>
          </div>
          <div>
            <span className="text-gray-400">Model ID</span>
            <p className="font-medium text-gray-700 font-mono text-[10px]">{result.model_id || "—"}</p>
          </div>
        </div>

        {result.description && (
          <div className="text-xs text-gray-500 border-t border-gray-100 pt-2">
            {result.description}
          </div>
        )}

        {result.training_notes && (
          <div className="text-xs text-gray-500 border-t border-gray-100 pt-2">
            <span className="text-gray-400">Training: </span>
            {result.training_notes}
          </div>
        )}
      </div>
    );
  },
});

export default ModelInfoCardToolUI;
