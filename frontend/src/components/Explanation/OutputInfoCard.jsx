import { normalizeToolResult } from "../../utils/normalizeToolResult";

const OutputInfoCardToolUI = {
  type: "backend",
  render: ({ result }) => {
    result = normalizeToolResult(result);

    if (!result) {
      return (
        <div className="animate-pulse space-y-2 rounded-lg border border-border p-4">
          <div className="h-3 w-1/4 rounded-sm bg-border" />
          <div className="h-12 rounded-sm bg-border" />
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
          Output Information
        </p>

        <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
          <div>
            <span className="text-muted-foreground/70">Model type</span>
            <p className="font-medium text-foreground">{result.model_type || "—"}</p>
          </div>
          <div>
            <span className="text-muted-foreground/70">Probabilities</span>
            <p className="font-medium text-foreground">
              {result.has_probabilities ? "Available" : "Not available"}
            </p>
          </div>
        </div>

        {result.classes?.length > 0 && (
          <div className="text-xs">
            <span className="text-muted-foreground/70">Output classes: </span>
            <span className="font-medium text-foreground">
              {result.classes.join(", ")}
            </span>
          </div>
        )}

        {result.output_description && (
          <div className="border-t border-border/50 pt-2 text-xs text-muted-foreground">
            {result.output_description}
          </div>
        )}
      </div>
    );
  },
};

export default OutputInfoCardToolUI;
