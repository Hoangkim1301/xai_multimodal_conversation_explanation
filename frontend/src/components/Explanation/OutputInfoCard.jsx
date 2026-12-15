import { normalizeToolResult } from "../../utils/normalizeToolResult";

const OutputInfoCardToolUI = {
  type: "backend",
  render: ({ result }) => {
    result = normalizeToolResult(result);

    if (!result) {
      return (
        <div className="animate-pulse space-y-2 rounded-lg border border-line p-4">
          <div className="h-3 w-1/4 rounded-sm bg-track" />
          <div className="h-12 rounded-sm bg-track" />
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
          Output Information
        </p>

        <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
          <div>
            <span className="text-faint">Model type</span>
            <p className="font-medium text-body">{result.model_type || "—"}</p>
          </div>
          <div>
            <span className="text-faint">Probabilities</span>
            <p className="font-medium text-body">
              {result.has_probabilities ? "Available" : "Not available"}
            </p>
          </div>
        </div>

        {result.classes?.length > 0 && (
          <div className="text-xs">
            <span className="text-faint">Output classes: </span>
            <span className="font-medium text-body">
              {result.classes.join(", ")}
            </span>
          </div>
        )}

        {result.output_description && (
          <div className="border-t border-line-soft pt-2 text-xs text-muted">
            {result.output_description}
          </div>
        )}
      </div>
    );
  },
};

export default OutputInfoCardToolUI;
