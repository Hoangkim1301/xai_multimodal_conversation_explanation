import { makeAssistantToolUI } from "@assistant-ui/react";

const WhatIfCardToolUI = makeAssistantToolUI({
  toolName: "explain_what_if",
  render: ({ args, result }) => {
    if (!result) {
      return (
        <div className="rounded-lg border border-gray-200 p-4 animate-pulse space-y-2">
          <div className="h-3 bg-gray-200 rounded w-1/4" />
          <div className="h-6 bg-gray-200 rounded w-1/3" />
          <div className="h-3 bg-gray-200 rounded w-1/2" />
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

    const confidencePct =
      result.confidence != null
        ? `${(result.confidence * 100).toFixed(1)}%`
        : "N/A";

    return (
      <div className="rounded-lg border border-indigo-200 bg-indigo-50 p-4 space-y-3">
        <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
          What-If Scenario
        </p>

        <div>
          <p className="text-xs text-gray-400 mb-1">Resulting prediction</p>
          <p className="text-2xl font-bold text-indigo-700">{result.prediction}</p>
          <p className="text-sm text-gray-600">Confidence: {confidencePct}</p>
        </div>

        {result.all_probabilities && (
          <div className="space-y-1.5">
            {Object.entries(result.all_probabilities).map(([cls, p]) => (
              <div key={cls} className="flex items-center gap-2 text-xs text-gray-600">
                <span className="w-12 font-medium truncate">{cls}</span>
                <div className="flex-1 bg-gray-200 rounded-full h-1.5 overflow-hidden">
                  <div
                    className="bg-indigo-500 h-1.5 rounded-full transition-all"
                    style={{ width: `${(p * 100).toFixed(1)}%` }}
                  />
                </div>
                <span className="w-10 text-right">{(p * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
        )}

        {result.input_features && (
          <details>
            <summary className="text-xs text-gray-400 cursor-pointer hover:text-gray-600">
              Hypothetical input values
            </summary>
            <div className="mt-1 grid grid-cols-2 gap-x-4 gap-y-0.5 text-xs text-gray-500">
              {Object.entries(result.input_features).map(([k, v]) => (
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

export default WhatIfCardToolUI;
