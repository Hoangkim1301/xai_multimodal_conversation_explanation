import { normalizeToolResult } from "../../utils/normalizeToolResult";

const DataInfoCardToolUI = {
  type: "backend",
  render: ({ result }) => {
    result = normalizeToolResult(result);

    if (!result) {
      return (
        <div className="animate-pulse space-y-2 rounded-lg border border-line p-4">
          <div className="h-3 w-1/4 rounded-sm bg-track" />
          <div className="h-16 rounded-sm bg-track" />
        </div>
      );
    }

    if (result.error) {
      return (
        <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700 dark:border-red-800 dark:bg-red-950/40 dark:text-red-300">
          {result.error}
        </div>
      );
    }

    return (
      <div className="space-y-3 rounded-lg border border-line bg-surface p-4">
        <p className="text-xs font-semibold uppercase tracking-wide text-muted">
          Dataset Information
        </p>

        <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
          <div>
            <span className="text-faint">Dataset</span>
            <p className="font-medium text-body">{result.dataset_name || "—"}</p>
          </div>
          <div>
            <span className="text-faint">Samples</span>
            <p className="font-medium text-body">{result.n_samples ?? "—"}</p>
          </div>
          <div>
            <span className="text-faint">Target classes</span>
            <p className="font-medium text-body">
              {(result.target_classes || []).join(", ") || "—"}
            </p>
          </div>
          <div>
            <span className="text-faint">Training data</span>
            <p className="font-medium text-body">
              {result.training_data_available ? "Available" : "Not uploaded"}
            </p>
          </div>
        </div>

        {result.description && (
          <div className="border-t border-line-soft pt-2 text-xs text-muted">
            {result.description}
          </div>
        )}

        {result.target_description && (
          <div className="border-t border-line-soft pt-2 text-xs text-muted">
            <span className="text-faint">Target: </span>
            {result.target_description}
          </div>
        )}

        {result.features?.length > 0 && (
          <details>
            <summary className="cursor-pointer text-xs text-faint hover:text-gray-600 dark:hover:text-gray-200">
              Features ({result.features.length})
            </summary>
            <div className="mt-1 space-y-1">
              {result.features.map((f) => (
                <div key={f.name} className="rounded-sm bg-canvas px-2 py-1 text-xs text-muted">
                  <span className="font-medium text-body">{f.name}</span>
                  <span className="text-faint"> ({f.dtype})</span>
                  {f.min != null && f.max != null && (
                    <span className="text-faint">
                      {" "}
                      [{f.min.toFixed(2)}, {f.max.toFixed(2)}]
                    </span>
                  )}
                  {f.description && (
                    <p className="ml-0 text-faint">{f.description}</p>
                  )}
                </div>
              ))}
            </div>
          </details>
        )}
      </div>
    );
  },
};

export default DataInfoCardToolUI;
