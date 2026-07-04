import { makeAssistantToolUI } from "@assistant-ui/react";
import Plot from "react-plotly.js";

// ── Grad-CAM heatmap view ──
function GradCamView({ result }) {
  const imageB64 = result.overlay_b64 || result.heatmap_b64 || null;
  const imageSrc = imageB64 ? `data:image/png;base64,${imageB64}` : null;

  return (
    <div className="rounded-lg border border-gray-200 bg-white p-4 space-y-3">
      <div className="flex items-center justify-between">
        <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">Image Explanation</p>
        <span className="text-xs font-mono text-gray-400 bg-gray-100 px-2 py-0.5 rounded">
          {result.method || "gradcam"}
        </span>
      </div>

      <p className="text-sm text-gray-700">
        Predicted: <span className="font-bold">{result.predicted_label}</span>
      </p>

      {imageSrc && (
        <div className="flex justify-center">
          <img
            src={imageSrc}
            alt="Grad-CAM heatmap overlay"
            className="max-w-full rounded-lg border border-gray-200"
            style={{ maxHeight: 300 }}
          />
        </div>
      )}

      {result.top_regions?.length > 0 && (
        <details>
          <summary className="text-xs text-gray-400 cursor-pointer hover:text-gray-600">
            Top attention regions ({result.top_regions.length})
          </summary>
          <div className="mt-1 space-y-1 text-xs text-gray-600">
            {result.top_regions.map((r, i) => (
              <div key={i}>
                Region at ({r.centroid_x}, {r.centroid_y}) — intensity: {r.mean_intensity.toFixed(3)}
              </div>
            ))}
          </div>
        </details>
      )}
    </div>
  );
}

// ── Text token highlighting view ──
function TextView({ result }) {
  const tokens = result.tokens || [];
  const weights = result.weights || [];

  return (
    <div className="rounded-lg border border-gray-200 bg-white p-4 space-y-3">
      <div className="flex items-center justify-between">
        <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">Text Explanation</p>
        <span className="text-xs font-mono text-gray-400 bg-gray-100 px-2 py-0.5 rounded">
          {result.method || "lime"}
        </span>
      </div>

      <p className="text-sm text-gray-700">
        Predicted: <span className="font-bold">{result.predicted_label}</span>
      </p>

      <div className="flex flex-wrap gap-1 leading-relaxed">
        {tokens.map((token, i) => {
          const weight = i < weights.length ? weights[i] : 0;
          const intensity = Math.min(Math.abs(weight) * 5, 1);
          const bgColor = weight >= 0
            ? `rgba(34, 197, 94, ${intensity})`
            : `rgba(239, 68, 68, ${intensity})`;
          return (
            <span
              key={i}
              className="rounded px-1 py-0.5 text-sm font-mono"
              style={{ backgroundColor: bgColor }}
              title={`${token}: ${weight.toFixed(4)}`}
            >
              {token}
            </span>
          );
        })}
      </div>

      {!tokens.length && result.highlighted_text && (
        <p className="text-sm text-gray-600 font-mono">{result.highlighted_text}</p>
      )}
    </div>
  );
}

// ── SHAP bar chart view (replaces ShapExplanation.jsx) ──
function ShapView({ result }) {
  return (
    <div className="rounded-lg border border-gray-200 bg-white p-4 space-y-3">
      <div className="flex items-center justify-between">
        <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">Local Explanation</p>
        <span className="text-xs font-mono text-gray-400 bg-gray-100 px-2 py-0.5 rounded">
          {result.method || "shap"}
        </span>
      </div>

      <p className="text-sm text-gray-700">
        Predicted: <span className="font-bold">{result.predicted_label}</span>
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
}

// ── Loading / Error helpers ──
function LoadingSkeleton() {
  return (
    <div className="rounded-lg border border-gray-200 p-4 animate-pulse space-y-2">
      <div className="h-3 bg-gray-200 rounded w-1/4" />
      <div className="h-24 bg-gray-200 rounded" />
      <div className="h-3 bg-gray-200 rounded w-1/3" />
    </div>
  );
}

function ErrorCard({ message }) {
  return (
    <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
      {message}
    </div>
  );
}

// ── Main dispatcher ──
const LocalExplanationToolUI = makeAssistantToolUI({
  toolName: "get_local_explanation",
  render: ({ args, result }) => {
    if (!result) return <LoadingSkeleton />;
    if (result.error) return <ErrorCard message={result.error} />;

    // Dispatch by modality based on result shape
    if (result.heatmap_b64 || result.overlay_b64) return <GradCamView result={result} />;
    if (result.tokens || result.highlighted_text) return <TextView result={result} />;
    return <ShapView result={result} />;
  },
});

export default LocalExplanationToolUI;
