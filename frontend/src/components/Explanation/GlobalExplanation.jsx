import { makeAssistantToolUI } from "@assistant-ui/react";
import Plot from "react-plotly.js";

const GlobalExplanationToolUI = makeAssistantToolUI({
  toolName: "get_global_explanation",
  render: ({ result }) => {
    if (!result) {
      return (
        <div className="rounded-lg border border-gray-200 p-4 animate-pulse space-y-2">
          <div className="h-3 bg-gray-200 rounded w-1/4" />
          <div className="h-32 bg-gray-200 rounded" />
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
        <div className="flex items-center justify-between">
          <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
            Global Feature Importance
          </p>
          <span className="text-xs font-mono text-gray-400 bg-gray-100 px-2 py-0.5 rounded">
            {result.method || "shap_global"}
          </span>
        </div>

        {result.plot_json && (
          <Plot
            data={result.plot_json.data}
            layout={result.plot_json.layout}
            config={{ displayModeBar: false, responsive: true }}
            style={{ width: "100%" }}
            useResizeHandler
          />
        )}

        {result.top_features && (
          <div className="space-y-1.5">
            {result.top_features.map((f) => (
              <div key={f.feature} className="flex items-center gap-2 text-xs">
                <span className="w-28 truncate font-medium text-gray-600">{f.feature}</span>
                <div className="flex-1 bg-gray-100 rounded-full h-2 overflow-hidden">
                  <div
                    className="bg-blue-500 h-2 rounded-full"
                    style={{ width: `${Math.min(f.importance * 100, 100)}%` }}
                  />
                </div>
                <span className="w-16 text-right text-gray-500">{f.importance.toFixed(4)}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    );
  },
});

export default GlobalExplanationToolUI;
