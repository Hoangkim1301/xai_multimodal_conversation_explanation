import { makeAssistantToolUI } from "@assistant-ui/react";

const WhyNotExplanationToolUI = makeAssistantToolUI({
  toolName: "explain_why_not",
  render: ({ args, result }) => {
    if (!result) {
      return (
        <div className="rounded-lg border border-gray-200 p-4 animate-pulse space-y-2">
          <div className="h-3 bg-gray-200 rounded w-1/3" />
          <div className="h-16 bg-gray-200 rounded" />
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

    if (result.note) {
      return (
        <div className="rounded-lg border border-blue-200 bg-blue-50 p-4 text-sm text-blue-700">
          {result.note}
        </div>
      );
    }

    return (
      <div className="rounded-lg border border-gray-200 bg-white p-4 space-y-3">
        <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
          Why Not {result.expected_label}?
        </p>

        <div className="flex gap-4 text-sm">
          <div>
            <span className="text-gray-400">Actual:</span>{" "}
            <span className="font-bold text-gray-700">{result.actual_prediction}</span>
          </div>
          <div>
            <span className="text-gray-400">Expected:</span>{" "}
            <span className="font-bold text-purple-700">{result.expected_label}</span>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-4">
          <div>
            <p className="text-xs font-semibold text-red-600 mb-1.5">
              Opposing Features ({result.opposing_features?.length || 0})
            </p>
            <div className="space-y-1">
              {result.opposing_features?.map((f) => (
                <div key={f.feature} className="text-xs bg-red-50 border border-red-100 rounded px-2 py-1">
                  <span className="font-medium text-red-800">{f.feature}</span>
                  <span className="text-red-600"> = {f.value}</span>
                  <br />
                  <span className="text-red-400">
                    SHAP: {f.expected_class_shap?.toFixed(4)}
                  </span>
                </div>
              ))}
              {(!result.opposing_features || result.opposing_features.length === 0) && (
                <p className="text-xs text-gray-400 italic">None</p>
              )}
            </div>
          </div>

          <div>
            <p className="text-xs font-semibold text-green-600 mb-1.5">
              Supporting Features ({result.supporting_features?.length || 0})
            </p>
            <div className="space-y-1">
              {result.supporting_features?.map((f) => (
                <div key={f.feature} className="text-xs bg-green-50 border border-green-100 rounded px-2 py-1">
                  <span className="font-medium text-green-800">{f.feature}</span>
                  <span className="text-green-600"> = {f.value}</span>
                  <br />
                  <span className="text-green-400">
                    SHAP: {f.expected_class_shap?.toFixed(4)}
                  </span>
                </div>
              ))}
              {(!result.supporting_features || result.supporting_features.length === 0) && (
                <p className="text-xs text-gray-400 italic">None</p>
              )}
            </div>
          </div>
        </div>
      </div>
    );
  },
});

export default WhyNotExplanationToolUI;
