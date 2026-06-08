import { makeAssistantToolUI } from "@assistant-ui/react";
import Plot from "react-plotly.js";

const ShapExplanationToolUI = makeAssistantToolUI({
  toolName: "get_local_explanation",
  render: ({ args, result }) => {
    if (!result) {
      return (
        <div className="rounded-lg border border-gray-200 p-4 animate-pulse space-y-2">
          <div className="h-3 bg-gray-200 rounded w-1/4" />
          <div className="h-24 bg-gray-200 rounded" />
          <div className="h-3 bg-gray-200 rounded w-1/3" />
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
            Local Explanation
          </p>
          <span className="text-xs font-mono text-gray-400 bg-gray-100 px-2 py-0.5 rounded">
            {result.method || "shap"}
          </span>
        </div>

        <p className="text-sm text-gray-700">
          Predicted:{" "}
          <span className="font-bold">{result.predicted_label}</span>
        </p>

        {result.plot_json && (
          <Plot
            data={result.plot_json.data}
            layout={result.plot_json.layout}
            config={{ displayModeBar: false, responsive: true }}
            style={{ width: "100%" }}
            useResizeHandler
          />
        )}

        {!result.plot_json && result.feature_importances && (
          <div className="space-y-1.5">
            {Object.entries(result.feature_importances).map(([feature, value]) => (
              <div key={feature} className="flex items-center gap-2 text-xs">
                <span className="w-28 truncate font-medium text-gray-600">{feature}</span>
                <div className="flex-1 bg-gray-100 rounded-full h-2 overflow-hidden">
                  <div
                    className={`h-2 rounded-full ${value >= 0 ? "bg-green-400" : "bg-red-400"}`}
                    style={{ width: `${Math.min(Math.abs(value) * 50, 100)}%` }}
                  />
                </div>
                <span className="w-16 text-right text-gray-500">{value.toFixed(4)}</span>
              </div>
            ))}
          </div>
        )}

        {result.top_positive?.length > 0 && (
          <details>
            <summary className="text-xs text-gray-400 cursor-pointer hover:text-gray-600">
              Top features pushing toward this prediction
            </summary>
            <div className="mt-1 text-xs text-green-700 space-y-0.5">
              {result.top_positive.map((f) => (
                <div key={f.feature}>
                  {f.feature} ({f.shap_value.toFixed(4)})
                </div>
              ))}
            </div>
          </details>
        )}

        {result.top_negative?.length > 0 && (
          <details>
            <summary className="text-xs text-gray-400 cursor-pointer hover:text-gray-600">
              Top features pushing against this prediction
            </summary>
            <div className="mt-1 text-xs text-red-700 space-y-0.5">
              {result.top_negative.map((f) => (
                <div key={f.feature}>
                  {f.feature} ({f.shap_value.toFixed(4)})
                </div>
              ))}
            </div>
          </details>
        )}
      </div>
    );
  },
});

export default ShapExplanationToolUI;
