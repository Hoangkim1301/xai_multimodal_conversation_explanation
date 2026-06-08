import { makeAssistantToolUI } from "@assistant-ui/react";

const HowToStillCardToolUI = makeAssistantToolUI({
  toolName: "explain_how_to_still_be_this",
  render: ({ result }) => {
    if (!result) {
      return (
        <div className="rounded-lg border border-gray-200 p-4 animate-pulse space-y-2">
          <div className="h-3 bg-gray-200 rounded w-1/3" />
          <div className="h-20 bg-gray-200 rounded" />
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
        <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
          Stability Analysis
        </p>

        <p className="text-sm text-gray-700">
          Current prediction:{" "}
          <span className="font-bold text-gray-800">{result.current_prediction}</span>
        </p>

        {result.stable_features?.length > 0 && (
          <div>
            <p className="text-xs font-semibold text-green-600 mb-1.5">
              Stable features ({result.stable_features.length})
            </p>
            <div className="space-y-1">
              {result.stable_features.map((f) => (
                <div key={f.feature} className="text-xs bg-green-50 border border-green-100 rounded px-2 py-1">
                  <span className="font-medium text-green-800">{f.feature}</span>
                  <span className="text-green-600"> = {f.original_value}</span>
                  <span className="text-green-400"> (tolerance: &plusmn;{(f.tolerance * 100).toFixed(0)}%)</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {result.sensitive_features?.length > 0 && (
          <div>
            <p className="text-xs font-semibold text-red-600 mb-1.5">
              Sensitive features ({result.sensitive_features.length})
            </p>
            <div className="space-y-1">
              {result.sensitive_features.map((f) => (
                <div key={f.feature} className="text-xs bg-red-50 border border-red-100 rounded px-2 py-1">
                  <span className="font-medium text-red-800">{f.feature}</span>
                  <span className="text-red-600"> = {f.original_value}</span>
                  <span className="text-red-400"> (flip rate: {(f.flip_rate * 100).toFixed(1)}%)</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {(!result.stable_features || result.stable_features.length === 0) &&
         (!result.sensitive_features || result.sensitive_features.length === 0) && (
          <p className="text-sm text-gray-400 italic">No stability data.</p>
        )}
      </div>
    );
  },
});

export default HowToStillCardToolUI;
