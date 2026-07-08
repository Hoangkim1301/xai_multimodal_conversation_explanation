import { makeAssistantToolUI } from "@assistant-ui/react";

function normalizeResult(result) {
  if (!result) return null;
  if (typeof result === "object") return result;

  if (typeof result === "string") {
    try {
      return JSON.parse(result);
    } catch {
      return { raw: result };
    }
  }

  return result;
}

function formatConfidence(value) {
  if (value == null || Number.isNaN(Number(value))) {
    return "N/A";
  }

  const numericValue = Number(value);
  if (numericValue >= 0 && numericValue <= 1) {
    return `${(numericValue * 100).toFixed(1)}%`;
  }

  return `${numericValue.toFixed(1)}%`;
}

function getConfidenceValue(data) {
  const candidates = [data?.confidence, data?.confidence_score, data?.confidenceScore];

  for (const candidate of candidates) {
    if (candidate != null && !Number.isNaN(Number(candidate))) {
      return candidate;
    }
  }

  const probabilities = data?.all_probabilities;
  const predictedLabel = data?.predicted_label ?? data?.predictedLabel;

  if (probabilities && predictedLabel != null) {
    const exactMatch = probabilities[predictedLabel];
    if (exactMatch != null && !Number.isNaN(Number(exactMatch))) {
      return exactMatch;
    }

    const normalizedLabel = String(predictedLabel).trim().toLowerCase();
    for (const [label, probability] of Object.entries(probabilities)) {
      if (
        String(label).trim().toLowerCase() === normalizedLabel &&
        probability != null &&
        !Number.isNaN(Number(probability))
      ) {
        return probability;
      }
    }
  }

  return null;
}

const PredictionCardToolUI = makeAssistantToolUI({
  toolName: "get_prediction",
  render: ({ args, result }) => {
    const data = normalizeResult(result);

    // Tool has been called but result not yet available - show skeleton.
    if (!data) {
      return (
        <div className="rounded-lg border border-gray-200 p-4 animate-pulse space-y-2">
          <div className="h-3 bg-gray-200 rounded w-1/4" />
          <div className="h-6 bg-gray-200 rounded w-1/2" />
          <div className="h-3 bg-gray-200 rounded w-1/3" />
        </div>
      );
    }

    if (data.error) {
      return (
        <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
          {data.error}
        </div>
      );
    }

    const predictedLabel = data.predicted_label ?? data.predictedLabel ?? "Unknown";
    const confidencePct = formatConfidence(getConfidenceValue(data));

    return (
      <div className="rounded-lg border border-blue-200 bg-blue-50 p-4 space-y-2">
        <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
          Prediction
        </p>
        <div className="space-y-0.5">
          <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
            Predicted label
          </p>
          <p className="text-2xl font-bold text-blue-700">{predictedLabel}</p>
        </div>
        <p className="text-sm text-gray-600">Confidence: {confidencePct}</p>

        {data.all_probabilities && (
          <div className="mt-3 space-y-1.5">
            {Object.entries(data.all_probabilities).map(([cls, p]) => (
              <div key={cls} className="flex items-center gap-2 text-xs text-gray-600">
                <span className="w-12 font-medium truncate">{cls}</span>
                <div className="flex-1 bg-gray-200 rounded-full h-1.5 overflow-hidden">
                  <div
                    className="bg-blue-500 h-1.5 rounded-full transition-all"
                    style={{ width: `${(p * 100).toFixed(1)}%` }}
                  />
                </div>
                <span className="w-10 text-right">{(p * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
        )}

        {args?.instance && (
          <details className="mt-2">
            <summary className="text-xs text-gray-400 cursor-pointer hover:text-gray-600">
              Input features
            </summary>
            <div className="mt-1 grid grid-cols-2 gap-x-4 gap-y-0.5 text-xs text-gray-500">
              {Object.entries(args.instance).map(([k, v]) => (
                <span key={k}>
                  <span className="font-medium">{k}:</span> {String(v)}
                </span>
              ))}
            </div>
          </details>
        )}
      </div>
    );
  },
});

export default PredictionCardToolUI;
