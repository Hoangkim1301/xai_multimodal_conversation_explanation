import { normalizeToolResult } from "../../utils/normalizeToolResult";

const DataInfoCardToolUI = {
  type: "backend",
  render: ({ result }) => {
    result = normalizeToolResult(result);

    if (!result) {
      return (
        <div className="animate-pulse space-y-2 rounded-lg border border-border p-4">
          <div className="h-3 w-1/4 rounded-sm bg-border" />
          <div className="h-16 rounded-sm bg-border" />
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
      <div className="space-y-3 rounded-lg border border-border bg-card p-4">
        <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
          Dataset Information
        </p>

        <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
          <div>
            <span className="text-muted-foreground/70">Dataset</span>
            <p className="font-medium text-foreground">{result.dataset_name || "—"}</p>
          </div>
          <div>
            <span className="text-muted-foreground/70">Samples</span>
            <p className="font-medium text-foreground">{result.n_samples ?? "—"}</p>
          </div>
          <div>
            <span className="text-muted-foreground/70">Target classes</span>
            <p className="font-medium text-foreground">
              {(result.target_classes || []).join(", ") || "—"}
            </p>
          </div>
          <div>
            <span className="text-muted-foreground/70">Training data</span>
            <p className="font-medium text-foreground">
              {result.training_data_available ? "Available" : "Not uploaded"}
            </p>
          </div>
        </div>

        {result.description && (
          <div className="border-t border-border/50 pt-2 text-xs text-muted-foreground">
            {result.description}
          </div>
        )}

        {result.target_description && (
          <div className="border-t border-border/50 pt-2 text-xs text-muted-foreground">
            <span className="text-muted-foreground/70">Target: </span>
            {result.target_description}
          </div>
        )}

        {result.features?.length > 0 && (
          <details>
            <summary className="cursor-pointer text-xs text-muted-foreground/70 hover:text-gray-600 dark:hover:text-gray-200">
              Features ({result.features.length})
            </summary>
            <div className="mt-1 space-y-1">
              {result.features.map((f) => (
                <div key={f.name} className="rounded-sm bg-muted px-2 py-1 text-xs text-muted-foreground">
                  <span className="font-medium text-foreground">{f.name}</span>
                  <span className="text-muted-foreground/70"> ({f.dtype})</span>
                  {f.min != null && f.max != null && (
                    <span className="text-muted-foreground/70">
                      {" "}
                      [{f.min.toFixed(2)}, {f.max.toFixed(2)}]
                    </span>
                  )}
                  {f.description && (
                    <p className="ml-0 text-muted-foreground/70">{f.description}</p>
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
