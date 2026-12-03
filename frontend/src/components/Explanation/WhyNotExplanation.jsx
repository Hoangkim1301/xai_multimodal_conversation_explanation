import { makeAssistantToolUI } from "@assistant-ui/react";
import { normalizeToolResult } from "../../utils/normalizeToolResult";
import PreprocessingNotice from "./PreprocessingNotice";

// ── Image Grad-CAM contrastive view ──
function WhyNotImageView({ result }) {
  const overlayB64 = result.original_overlay_b64 || result.overlay_b64;
  const overlaySrc = overlayB64
    ? `data:image/png;base64,${overlayB64}`
    : null;
  const visualizationSpace = result.visualization_space === "original"
    ? "original image"
    : "model input";

  return (
    <div className="space-y-3 rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-900">
      <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
        Why Not {result.expected_label}?
      </p>

      <div className="flex gap-4 text-sm">
        <div>
          <span className="text-gray-400 dark:text-gray-500">Actual:</span>{" "}
          <span className="font-bold text-gray-700 dark:text-gray-200">{result.actual_prediction}</span>
        </div>
        <div>
          <span className="text-gray-400 dark:text-gray-500">Expected:</span>{" "}
          <span className="font-bold text-purple-700 dark:text-purple-300">{result.expected_label}</span>
        </div>
      </div>

      <PreprocessingNotice result={result} visualization />

      {overlaySrc && (
        <div className="flex justify-center">
          <img
            src={overlaySrc}
            alt={`GEFA attribution heatmap for ${result.expected_label} in ${visualizationSpace}`}
            className="max-w-full rounded-lg border border-gray-200 dark:border-gray-700"
            style={{ maxHeight: 300 }}
          />
        </div>
      )}

      {result.note && <p className="text-xs italic text-gray-500 dark:text-gray-400">{result.note}</p>}
    </div>
  );
}

// ── Text token contrastive view ──
function WhyNotTextView({ result }) {
  const tokens = result.tokens || [];
  const weights = result.weights || [];

  return (
    <div className="space-y-3 rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-900">
      <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
        Why Not {result.expected_label}?
      </p>

      <div className="flex gap-4 text-sm">
        <div>
          <span className="text-gray-400 dark:text-gray-500">Actual:</span>{" "}
          <span className="font-bold text-gray-700 dark:text-gray-200">{result.actual_prediction}</span>
        </div>
        <div>
          <span className="text-gray-400 dark:text-gray-500">Expected:</span>{" "}
          <span className="font-bold text-purple-700 dark:text-purple-300">{result.expected_label}</span>
        </div>
      </div>

      <div className="flex flex-wrap gap-1 leading-relaxed">
        {tokens.map((token, i) => {
          const weight = i < weights.length ? weights[i] : 0;
          const intensity = Math.min(Math.abs(weight) * 5, 1);
          const bgColor =
            weight >= 0
              ? `rgba(34, 197, 94, ${intensity})` // green: supports expected
              : `rgba(239, 68, 68, ${intensity})`; // red: opposes expected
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

      {result.note && <p className="text-xs italic text-gray-500 dark:text-gray-400">{result.note}</p>}
    </div>
  );
}

// ── Tabular feature contrastive view ──
function WhyNotTabularView({ result }) {
  return (
    <div className="space-y-3 rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-900">
      <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
        Why Not {result.expected_label}?
      </p>

      <div className="flex gap-4 text-sm">
        <div>
          <span className="text-gray-400 dark:text-gray-500">Actual:</span>{" "}
          <span className="font-bold text-gray-700 dark:text-gray-200">{result.actual_prediction}</span>
        </div>
        <div>
          <span className="text-gray-400 dark:text-gray-500">Expected:</span>{" "}
          <span className="font-bold text-purple-700 dark:text-purple-300">{result.expected_label}</span>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-4">
        <div>
          <p className="text-xs font-semibold text-red-600 mb-1.5">
            Opposing Features ({result.opposing_features?.length || 0})
          </p>
          <div className="space-y-1">
            {result.opposing_features?.map((f) => (
              <div key={f.feature} className="rounded border border-red-100 bg-red-50 px-2 py-1 text-xs dark:border-red-800 dark:bg-red-950/40">
                <span className="font-medium text-red-800 dark:text-red-300">{f.feature}</span>
                <span className="text-red-600 dark:text-red-400"> = {f.value}</span>
                <br />
                <span className="text-red-400 dark:text-red-500">
                  SHAP: {f.expected_class_shap?.toFixed(4)}
                </span>
              </div>
            ))}
            {(!result.opposing_features || result.opposing_features.length === 0) && (
              <p className="text-xs italic text-gray-400 dark:text-gray-500">None</p>
            )}
          </div>
        </div>

        <div>
          <p className="text-xs font-semibold text-green-600 mb-1.5">
            Supporting Features ({result.supporting_features?.length || 0})
          </p>
          <div className="space-y-1">
            {result.supporting_features?.map((f) => (
              <div key={f.feature} className="rounded border border-green-100 bg-green-50 px-2 py-1 text-xs dark:border-green-800 dark:bg-green-950/40">
                <span className="font-medium text-green-800 dark:text-green-300">{f.feature}</span>
                <span className="text-green-600 dark:text-green-400"> = {f.value}</span>
                <br />
                <span className="text-green-400 dark:text-green-500">
                  SHAP: {f.expected_class_shap?.toFixed(4)}
                </span>
              </div>
            ))}
            {(!result.supporting_features || result.supporting_features.length === 0) && (
              <p className="text-xs italic text-gray-400 dark:text-gray-500">None</p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

const WhyNotExplanationToolUI = makeAssistantToolUI({
  toolName: "explain_why_not",
  render: ({ args, result }) => {
    const data = normalizeToolResult(result);

    if (!data) {
      return (
        <div className="animate-pulse space-y-2 rounded-lg border border-gray-200 p-4 dark:border-gray-700">
          <div className="h-3 w-1/3 rounded bg-gray-200 dark:bg-gray-700" />
          <div className="h-16 rounded bg-gray-200 dark:bg-gray-700" />
        </div>
      );
    }

    if (data.error) {
      return (
        <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700 dark:border-red-800 dark:bg-red-950/40 dark:text-red-300">
          {data.error}
          {data.raw && <pre className="mt-2 whitespace-pre-wrap break-words text-xs">{data.raw}</pre>}
        </div>
      );
    }

    if (data.note && !data.overlay_b64 && !data.tokens) {
      return (
        <div className="rounded-lg border border-blue-200 bg-blue-50 p-4 text-sm text-blue-700 dark:border-blue-800 dark:bg-blue-950/40 dark:text-blue-300">
          <PreprocessingNotice result={data} />
          {data.note}
        </div>
      );
    }

    // Dispatch by modality based on result shape
    if (data.heatmap_b64 || data.overlay_b64) return <WhyNotImageView result={data} />;
    if (data.tokens) return <WhyNotTextView result={data} />;
    return <WhyNotTabularView result={data} />;
  },
});

export default WhyNotExplanationToolUI;
