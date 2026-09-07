import { makeAssistantToolUI } from "@assistant-ui/react";
import { normalizeToolResult } from "../../utils/normalizeToolResult";

const DataInfoCardToolUI = makeAssistantToolUI({
  toolName: "get_data_information",
  render: ({ result }) => {
    result = normalizeToolResult(result);

    if (!result) {
      return (
        <div className="animate-pulse space-y-2 rounded-lg border border-gray-200 p-4 dark:border-gray-700">
          <div className="h-3 w-1/4 rounded bg-gray-200 dark:bg-gray-700" />
          <div className="h-16 rounded bg-gray-200 dark:bg-gray-700" />
        </div>
      );
    }

    if (result.error) {
      return (
        <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700 dark:border-red-800 dark:bg-red-950/40 dark:text-red-300">
          {result.error}
        </div>
      );
    }

    return (
      <div className="space-y-3 rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-900">
        <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
          Dataset Information
        </p>

        <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
          <div>
            <span className="text-gray-400 dark:text-gray-500">Dataset</span>
            <p className="font-medium text-gray-700 dark:text-gray-200">{result.dataset_name || "—"}</p>
          </div>
          <div>
            <span className="text-gray-400 dark:text-gray-500">Samples</span>
            <p className="font-medium text-gray-700 dark:text-gray-200">{result.n_samples ?? "—"}</p>
          </div>
          <div>
            <span className="text-gray-400 dark:text-gray-500">Target classes</span>
            <p className="font-medium text-gray-700 dark:text-gray-200">
              {(result.target_classes || []).join(", ") || "—"}
            </p>
          </div>
          <div>
            <span className="text-gray-400 dark:text-gray-500">Training data</span>
            <p className="font-medium text-gray-700 dark:text-gray-200">
              {result.training_data_available ? "Available" : "Not uploaded"}
            </p>
          </div>
        </div>

        {result.description && (
          <div className="border-t border-gray-100 pt-2 text-xs text-gray-500 dark:border-gray-800 dark:text-gray-400">
            {result.description}
          </div>
        )}

        {result.target_description && (
          <div className="border-t border-gray-100 pt-2 text-xs text-gray-500 dark:border-gray-800 dark:text-gray-400">
            <span className="text-gray-400 dark:text-gray-500">Target: </span>
            {result.target_description}
          </div>
        )}

        {result.features?.length > 0 && (
          <details>
            <summary className="cursor-pointer text-xs text-gray-400 hover:text-gray-600 dark:text-gray-500 dark:hover:text-gray-200">
              Features ({result.features.length})
            </summary>
            <div className="mt-1 space-y-1">
              {result.features.map((f) => (
                <div key={f.name} className="rounded bg-gray-50 px-2 py-1 text-xs text-gray-500 dark:bg-gray-950 dark:text-gray-400">
                  <span className="font-medium text-gray-700 dark:text-gray-200">{f.name}</span>
                  <span className="text-gray-400 dark:text-gray-500"> ({f.dtype})</span>
                  {f.min != null && f.max != null && (
                    <span className="text-gray-400 dark:text-gray-500">
                      {" "}
                      [{f.min.toFixed(2)}, {f.max.toFixed(2)}]
                    </span>
                  )}
                  {f.description && (
                    <p className="ml-0 text-gray-400 dark:text-gray-500">{f.description}</p>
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
