import { makeAssistantToolUI } from "@assistant-ui/react";
import { normalizeToolResult } from "../../utils/normalizeToolResult";

const OutputInfoCardToolUI = makeAssistantToolUI({
  toolName: "get_output_information",
  render: ({ result }) => {
    result = normalizeToolResult(result);

    if (!result) {
      return (
        <div className="animate-pulse space-y-2 rounded-lg border border-gray-200 p-4 dark:border-gray-700">
          <div className="h-3 w-1/4 rounded bg-gray-200 dark:bg-gray-700" />
          <div className="h-12 rounded bg-gray-200 dark:bg-gray-700" />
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
          Output Information
        </p>

        <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
          <div>
            <span className="text-gray-400 dark:text-gray-500">Model type</span>
            <p className="font-medium text-gray-700 dark:text-gray-200">{result.model_type || "—"}</p>
          </div>
          <div>
            <span className="text-gray-400 dark:text-gray-500">Probabilities</span>
            <p className="font-medium text-gray-700 dark:text-gray-200">
              {result.has_probabilities ? "Available" : "Not available"}
            </p>
          </div>
        </div>

        {result.classes?.length > 0 && (
          <div className="text-xs">
            <span className="text-gray-400 dark:text-gray-500">Output classes: </span>
            <span className="font-medium text-gray-700 dark:text-gray-200">
              {result.classes.join(", ")}
            </span>
          </div>
        )}

        {result.output_description && (
          <div className="border-t border-gray-100 pt-2 text-xs text-gray-500 dark:border-gray-800 dark:text-gray-400">
            {result.output_description}
          </div>
        )}
      </div>
    );
  },
});

export default OutputInfoCardToolUI;
