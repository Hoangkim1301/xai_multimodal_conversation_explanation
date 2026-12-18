
function normalizeResult(result) {
  if (!result) return null;
  if (typeof result === "object") return result;

  if (typeof result === "string") {
    try {
      return JSON.parse(result);
    } catch {
      return { raw: result };
    }
  }

  return result;
}

const LlmOpinionCardToolUI = {
  type: "backend",
  render: ({ args, result }) => {
    const data = normalizeResult(result);

    if (!data) {
      return (
        <div className="animate-pulse space-y-2 rounded-lg border border-amber-200 bg-amber-50 p-4 dark:border-amber-800 dark:bg-amber-950/40">
          <div className="h-3 w-1/4 rounded-sm bg-amber-100 dark:bg-amber-900" />
          <div className="h-6 w-1/2 rounded-sm bg-amber-100 dark:bg-amber-900" />
          <div className="h-3 w-2/3 rounded-sm bg-amber-100 dark:bg-amber-900" />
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

    return (
      <div className="space-y-2 rounded-lg border border-amber-200 bg-amber-50 p-4 dark:border-amber-800 dark:bg-amber-950/40">
        <p className="text-xs font-semibold uppercase tracking-wide text-amber-700 dark:text-amber-300">
          LLM Opinion
        </p>
        <p className="text-2xl font-bold text-amber-800 dark:text-amber-200">
          {data.opinion_label ?? "Unknown"}
        </p>
        <p className="text-sm text-foreground">
          Confidence: {data.confidence_level ?? data.confidenceLevel ?? "unknown"}
        </p>
        <p className="text-sm text-foreground">{data.rationale}</p>

        {Array.isArray(data.alternatives) && data.alternatives.length > 0 && (
          <div className="text-xs text-muted-foreground">
            <span className="font-semibold">Alternatives:</span>{" "}
            {data.alternatives.join(", ")}
          </div>
        )}

        <div className="rounded-sm border border-amber-200 bg-white/70 p-2 text-xs text-amber-900 dark:border-amber-800 dark:bg-gray-900/40 dark:text-amber-200">
          {data.warning ?? "This is an LLM opinion, not the uploaded model's prediction."}
        </div>

        {args?.instance && (
          <details className="mt-2">
            <summary className="cursor-pointer text-xs text-muted-foreground/70 hover:text-gray-600 dark:hover:text-gray-200">
              Input features
            </summary>
            <div className="mt-1 grid grid-cols-2 gap-x-4 gap-y-0.5 text-xs text-muted-foreground">
              {Object.entries(args.instance).map(([k, v]) => (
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
};

export default LlmOpinionCardToolUI;
