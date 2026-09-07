import { makeAssistantToolUI } from "@assistant-ui/react";
import Plot from "react-plotly.js";
import { normalizeToolResult } from "../../utils/normalizeToolResult";

const GlobalExplanationToolUI = makeAssistantToolUI({
  toolName: "get_global_explanation",
  render: ({ result }) => {
    const data = normalizeToolResult(result);

    if (!data) {
      return (
        <div className="animate-pulse space-y-2 rounded-lg border border-gray-200 p-4 dark:border-gray-700">
          <div className="h-3 w-1/4 rounded bg-gray-200 dark:bg-gray-700" />
          <div className="h-32 rounded bg-gray-200 dark:bg-gray-700" />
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

    return (
      <div className="space-y-3 rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-900">
        <div className="flex items-center justify-between">
          <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
            Global Feature Importance
          </p>
          <span className="rounded bg-gray-100 px-2 py-0.5 font-mono text-xs text-gray-400 dark:bg-gray-800 dark:text-gray-500">
            {data.method || "shap_global"}
          </span>
        </div>

        {data.plot_json && (
          <Plot
            data={data.plot_json.data}
            layout={data.plot_json.layout}
            config={{ displayModeBar: false, responsive: true }}
            style={{ width: "100%" }}
            useResizeHandler
          />
        )}

        {data.top_features && (
          <div className="space-y-1.5">
            {data.top_features.map((f) => (
              <div key={f.feature} className="flex items-center gap-2 text-xs">
                <span className="w-28 truncate font-medium text-gray-600 dark:text-gray-300">{f.feature}</span>
                <div className="h-2 flex-1 overflow-hidden rounded-full bg-gray-100 dark:bg-gray-800">
                  <div
                    className="bg-blue-500 h-2 rounded-full"
                    style={{ width: `${Math.min(f.importance * 100, 100)}%` }}
                  />
                </div>
                <span className="w-16 text-right text-gray-500 dark:text-gray-400">{f.importance.toFixed(4)}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    );
  },
});

export default GlobalExplanationToolUI;
