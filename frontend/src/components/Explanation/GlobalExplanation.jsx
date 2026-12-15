import Plot from "react-plotly.js";
import { normalizeToolResult } from "../../utils/normalizeToolResult";

const GlobalExplanationToolUI = {
  type: "backend",
  render: ({ result }) => {
    const data = normalizeToolResult(result);

    if (!data) {
      return (
        <div className="animate-pulse space-y-2 rounded-lg border border-line p-4">
          <div className="h-3 w-1/4 rounded-sm bg-track" />
          <div className="h-32 rounded-sm bg-track" />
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
      <div className="space-y-3 rounded-lg border border-line bg-surface p-4">
        <div className="flex items-center justify-between">
          <p className="text-xs font-semibold uppercase tracking-wide text-muted">
            Global Feature Importance
          </p>
          <span className="rounded-sm bg-subtle px-2 py-0.5 font-mono text-xs text-faint">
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
                <span className="w-28 truncate font-medium text-soft">{f.feature}</span>
                <div className="h-2 flex-1 overflow-hidden rounded-full bg-subtle">
                  <div
                    className="bg-blue-500 h-2 rounded-full"
                    style={{ width: `${Math.min(f.importance * 100, 100)}%` }}
                  />
                </div>
                <span className="w-16 text-right text-muted">{f.importance.toFixed(4)}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    );
  },
};

export default GlobalExplanationToolUI;
