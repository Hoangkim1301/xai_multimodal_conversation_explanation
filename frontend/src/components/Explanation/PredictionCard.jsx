import { makeAssistantToolUI } from "@assistant-ui/react";
import PreprocessingNotice from "./PreprocessingNotice";
import { getDisplayableInputFeatures } from "../../utils/inputFeatures";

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
        <div className="animate-pulse space-y-2 rounded-lg border border-gray-200 p-4 dark:border-gray-700">
          <div className="h-3 w-1/4 rounded bg-gray-200 dark:bg-gray-700" />
          <div className="h-6 w-1/2 rounded bg-gray-200 dark:bg-gray-700" />
          <div className="h-3 w-1/3 rounded bg-gray-200 dark:bg-gray-700" />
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

    const predictedLabel = data.predicted_label ?? data.predictedLabel ?? "Unknown";
    const confidencePct = formatConfidence(getConfidenceValue(data));
    const inputFeatures = getDisplayableInputFeatures(args?.instance);

    return (
      <div className="space-y-2 rounded-lg border border-blue-200 bg-blue-50 p-4 dark:border-blue-800 dark:bg-blue-950/40">
        <p className="text-xs font-semibold tracking-wide text-gray-500 dark:text-gray-400">
          get prediction
        </p>
        {inputFeatures.length > 0 && (
          <div className="border-b border-gray-100 pb-3 dark:border-gray-700">
            <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
              Input features
            </p>
            <dl className="mt-2 grid grid-cols-1 gap-1.5 sm:grid-cols-2">
              {inputFeatures.map(([key, value]) => (
                <div
                  key={key}
                  className="min-w-0 rounded-md bg-gray-50 px-2 py-1 dark:bg-gray-800"
                >
                  <dt className="truncate text-[11px] font-medium text-gray-500 dark:text-gray-400">
                    {key}
                  </dt>
                  <dd className="break-words text-xs text-gray-700 dark:text-gray-200">
                    {String(value)}
                  </dd>
                </div>
              ))}
            </dl>
          </div>
        )}
        <div className="space-y-0.5">
          <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
            Predicted label
          </p>
          <p className="text-2xl font-bold text-blue-700 dark:text-blue-300">{predictedLabel}</p>
        </div>
        <p className="text-sm text-gray-600 dark:text-gray-300">Confidence: {confidencePct}</p>

        <PreprocessingNotice result={data} />

        {data.all_probabilities && (
          <div className="mt-3 space-y-1.5">
            {Object.entries(data.all_probabilities).map(([cls, p]) => (
              <div key={cls} className="flex items-center gap-2 text-xs text-gray-600 dark:text-gray-300">
                <span className="w-12 font-medium truncate">{cls}</span>
                <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-gray-200 dark:bg-gray-700">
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

      </div>
    );
  },
});

export default PredictionCardToolUI;
