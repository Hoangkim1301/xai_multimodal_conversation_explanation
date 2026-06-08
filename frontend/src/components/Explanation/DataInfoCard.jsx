import { makeAssistantToolUI } from "@assistant-ui/react";

const DataInfoCardToolUI = makeAssistantToolUI({
  toolName: "get_data_information",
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
          Dataset Information
        </p>

        <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
          <div>
            <span className="text-gray-400">Dataset</span>
            <p className="font-medium text-gray-700">{result.dataset_name || "—"}</p>
          </div>
          <div>
            <span className="text-gray-400">Samples</span>
            <p className="font-medium text-gray-700">{result.n_samples ?? "—"}</p>
          </div>
          <div>
            <span className="text-gray-400">Target classes</span>
            <p className="font-medium text-gray-700">
              {(result.target_classes || []).join(", ") || "—"}
            </p>
          </div>
          <div>
            <span className="text-gray-400">Training data</span>
            <p className="font-medium text-gray-700">
              {result.training_data_available ? "Available" : "Not uploaded"}
            </p>
          </div>
        </div>

        {result.description && (
          <div className="text-xs text-gray-500 border-t border-gray-100 pt-2">
            {result.description}
          </div>
        )}

        {result.target_description && (
          <div className="text-xs text-gray-500 border-t border-gray-100 pt-2">
            <span className="text-gray-400">Target: </span>
            {result.target_description}
          </div>
        )}

        {result.features?.length > 0 && (
          <details>
            <summary className="text-xs text-gray-400 cursor-pointer hover:text-gray-600">
              Features ({result.features.length})
            </summary>
            <div className="mt-1 space-y-1">
              {result.features.map((f) => (
                <div key={f.name} className="text-xs text-gray-500 bg-gray-50 rounded px-2 py-1">
                  <span className="font-medium text-gray-700">{f.name}</span>
                  <span className="text-gray-400"> ({f.dtype})</span>
                  {f.min != null && f.max != null && (
                    <span className="text-gray-400">
                      {" "}
                      [{f.min.toFixed(2)}, {f.max.toFixed(2)}]
                    </span>
                  )}
                  {f.description && (
                    <p className="text-gray-400 ml-0">{f.description}</p>
                  )}
                </div>
              ))}
            </div>
          </details>
        )}
      </div>
    );
  },
});

export default DataInfoCardToolUI;
