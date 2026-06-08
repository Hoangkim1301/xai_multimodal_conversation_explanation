import { makeAssistantToolUI } from "@assistant-ui/react";

const PerformanceMetricsToolUI = makeAssistantToolUI({
  toolName: "get_model_performance",
  render: ({ result }) => {
    if (!result) {
      return (
        <div className="rounded-lg border border-gray-200 p-4 animate-pulse space-y-2">
          <div className="h-3 bg-gray-200 rounded w-1/4" />
          <div className="grid grid-cols-2 gap-2">
            <div className="h-12 bg-gray-200 rounded" />
            <div className="h-12 bg-gray-200 rounded" />
          </div>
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

    const metricLabels = {
      accuracy: "Accuracy",
      f1_macro: "F1 (Macro)",
      precision_macro: "Precision (Macro)",
      recall_macro: "Recall (Macro)",
      roc_auc: "ROC-AUC",
      roc_auc_macro: "ROC-AUC (Macro)",
    };

    const metricEntries = Object.entries(result).filter(
      ([key]) => key in metricLabels && result[key] != null
    );

    return (
      <div className="rounded-lg border border-gray-200 bg-white p-4 space-y-3">
        <div className="flex items-center justify-between">
          <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
            Model Performance
          </p>
          <span className="text-xs text-gray-400">
            n={result.n_samples}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2">
          {metricEntries.map(([key, value]) => (
            <div
              key={key}
              className="rounded-lg border border-gray-100 bg-gray-50 p-3 text-center"
            >
              <p className="text-xs text-gray-400 mb-1">
                {metricLabels[key] || key}
              </p>
              <p className="text-lg font-bold text-gray-800">
                {typeof value === "number" ? (value * 100).toFixed(1) + "%" : String(value)}
              </p>
            </div>
          ))}
        </div>
      </div>
    );
  },
});

export default PerformanceMetricsToolUI;
