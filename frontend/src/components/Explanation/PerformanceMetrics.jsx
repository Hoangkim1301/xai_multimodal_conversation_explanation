import { normalizeToolResult } from "../../utils/normalizeToolResult";

const PerformanceMetricsToolUI = {
  type: "backend",
  render: ({ result }) => {
    const data = normalizeToolResult(result);

    if (!data) {
      return (
        <div className="animate-pulse space-y-2 rounded-lg border border-line p-4">
          <div className="h-3 w-1/4 rounded-sm bg-track" />
          <div className="grid grid-cols-2 gap-2">
            <div className="h-12 rounded-sm bg-track" />
            <div className="h-12 rounded-sm bg-track" />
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
      <div className="space-y-3 rounded-lg border border-line bg-surface p-4">
        <div className="flex items-center justify-between">
          <p className="text-xs font-semibold uppercase tracking-wide text-muted">
            Model Performance
          </p>
          <span className="text-xs text-faint">
            n={data.n_samples}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2">
          {metricEntries.map(([key, value]) => (
            <div
              key={key}
              className="rounded-lg border border-line-soft bg-canvas p-3 text-center"
            >
              <p className="mb-1 text-xs text-faint">
                {metricLabels[key] || key}
              </p>
              <p className="text-lg font-bold text-strong">
                {typeof value === "number" ? (value * 100).toFixed(1) + "%" : String(value)}
              </p>
            </div>
          ))}
        </div>
      </div>
    );
  },
};

export default PerformanceMetricsToolUI;
