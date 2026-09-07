import { makeAssistantToolUI } from "@assistant-ui/react";
import { normalizeToolResult } from "../../utils/normalizeToolResult";

const PerformanceMetricsToolUI = makeAssistantToolUI({
  toolName: "get_model_performance",
  render: ({ result }) => {
    const data = normalizeToolResult(result);

    if (!data) {
      return (
        <div className="animate-pulse space-y-2 rounded-lg border border-gray-200 p-4 dark:border-gray-700">
          <div className="h-3 w-1/4 rounded bg-gray-200 dark:bg-gray-700" />
          <div className="grid grid-cols-2 gap-2">
            <div className="h-12 rounded bg-gray-200 dark:bg-gray-700" />
            <div className="h-12 rounded bg-gray-200 dark:bg-gray-700" />
          </div>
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

    const metricLabels = {
      accuracy: "Accuracy",
      f1_macro: "F1 (Macro)",
      precision_macro: "Precision (Macro)",
      recall_macro: "Recall (Macro)",
      roc_auc: "ROC-AUC",
      roc_auc_macro: "ROC-AUC (Macro)",
    };

    const metricEntries = Object.entries(data).filter(
      ([key]) => key in metricLabels && data[key] != null
    );

    return (
      <div className="space-y-3 rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-900">
        <div className="flex items-center justify-between">
          <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
            Model Performance
          </p>
          <span className="text-xs text-gray-400 dark:text-gray-500">
            n={data.n_samples}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2">
          {metricEntries.map(([key, value]) => (
            <div
              key={key}
              className="rounded-lg border border-gray-100 bg-gray-50 p-3 text-center dark:border-gray-800 dark:bg-gray-950"
            >
              <p className="mb-1 text-xs text-gray-400 dark:text-gray-500">
                {metricLabels[key] || key}
              </p>
              <p className="text-lg font-bold text-gray-800 dark:text-gray-100">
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
