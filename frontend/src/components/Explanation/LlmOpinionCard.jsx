import { makeAssistantToolUI } from "@assistant-ui/react";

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

const LlmOpinionCardToolUI = makeAssistantToolUI({
  toolName: "get_llm_opinion",
  render: ({ args, result }) => {
    const data = normalizeResult(result);

    if (!data) {
      return (
        <div className="rounded-lg border border-amber-200 bg-amber-50 p-4 animate-pulse space-y-2">
          <div className="h-3 bg-amber-100 rounded w-1/4" />
          <div className="h-6 bg-amber-100 rounded w-1/2" />
          <div className="h-3 bg-amber-100 rounded w-2/3" />
        </div>
      );
    }

    if (data.error) {
      return (
        <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
          {data.error}
        </div>
      );
    }

    return (
      <div className="rounded-lg border border-amber-200 bg-amber-50 p-4 space-y-2">
        <p className="text-xs font-semibold text-amber-700 uppercase tracking-wide">
          LLM Opinion
        </p>
        <p className="text-2xl font-bold text-amber-800">
          {data.opinion_label ?? "Unknown"}
        </p>
        <p className="text-sm text-gray-700">
          Confidence: {data.confidence_level ?? data.confidenceLevel ?? "unknown"}
        </p>
        <p className="text-sm text-gray-700">{data.rationale}</p>

        {Array.isArray(data.alternatives) && data.alternatives.length > 0 && (
          <div className="text-xs text-gray-600">
            <span className="font-semibold">Alternatives:</span>{" "}
            {data.alternatives.join(", ")}
          </div>
        )}

        <div className="rounded border border-amber-200 bg-white/70 p-2 text-xs text-amber-900">
          {data.warning ?? "This is an LLM opinion, not the uploaded model's prediction."}
        </div>

        {args?.instance && (
          <details className="mt-2">
            <summary className="text-xs text-gray-400 cursor-pointer hover:text-gray-600">
              Input features
            </summary>
            <div className="mt-1 grid grid-cols-2 gap-x-4 gap-y-0.5 text-xs text-gray-500">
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
});

export default LlmOpinionCardToolUI;
