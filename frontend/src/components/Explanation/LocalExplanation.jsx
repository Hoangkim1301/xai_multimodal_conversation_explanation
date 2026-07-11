import { makeAssistantToolUI } from "@assistant-ui/react";

function normalizeResult(result) {
  if (!result || typeof result === "object") return result;

  try {
    return JSON.parse(result);
  } catch {
    return { error: String(result) };
  }
}

// ── Grad-CAM heatmap view ──
function GradCamView({ result }) {
  const imageB64 = result.overlay_b64 || result.heatmap_b64 || null;
  const imageSrc = imageB64 ? `data:image/png;base64,${imageB64}` : null;

  return (
    <div className="rounded-lg border border-gray-200 bg-white p-4 space-y-3">
      <div className="flex items-center justify-between">
        <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">Image Explanation</p>
        <span className="text-xs font-mono text-gray-400 bg-gray-100 px-2 py-0.5 rounded">
          {result.method || "gradcam"}
        </span>
      </div>

      <p className="text-sm text-gray-700">
        Predicted: <span className="font-bold">{result.predicted_label}</span>
      </p>

      {imageSrc && (
        <div className="flex justify-center">
          <img
            src={imageSrc}
            alt="Grad-CAM heatmap overlay"
            className="max-w-full rounded-lg border border-gray-200"
            style={{ maxHeight: 300 }}
          />
        </div>
      )}

      {result.top_regions?.length > 0 && (
        <details>
          <summary className="text-xs text-gray-400 cursor-pointer hover:text-gray-600">
            Top attention regions ({result.top_regions.length})
          </summary>
          <div className="mt-1 space-y-1 text-xs text-gray-600">
            {result.top_regions.map((r, i) => (
              <div key={i}>
                Region at ({r.centroid_x}, {r.centroid_y}) — intensity: {r.mean_intensity.toFixed(3)}
              </div>
            ))}
          </div>
        </details>
      )}
    </div>
  );
}

// ── Text token highlighting view ──
function TextView({ result }) {
  const tokens = result.tokens || [];
  const weights = result.weights || [];

  return (
    <div className="rounded-lg border border-gray-200 bg-white p-4 space-y-3">
      <div className="flex items-center justify-between">
        <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">Text Explanation</p>
        <span className="text-xs font-mono text-gray-400 bg-gray-100 px-2 py-0.5 rounded">
          {result.method || "lime"}
        </span>
      </div>

      <p className="text-sm text-gray-700">
        Predicted: <span className="font-bold">{result.predicted_label}</span>
      </p>

      <div className="flex flex-wrap gap-1 leading-relaxed">
        {tokens.map((token, i) => {
          const weight = i < weights.length ? weights[i] : 0;
          const intensity = Math.min(Math.abs(weight) * 5, 1);
          const bgColor = weight >= 0
            ? `rgba(34, 197, 94, ${intensity})`
            : `rgba(239, 68, 68, ${intensity})`;
          return (
            <span
              key={i}
              className="rounded px-1 py-0.5 text-sm font-mono"
              style={{ backgroundColor: bgColor }}
              title={`${token}: ${weight.toFixed(4)}`}
            >
              {token}
            </span>
          );
        })}
      </div>

      {!tokens.length && result.highlighted_text && (
        <p className="text-sm text-gray-600 font-mono">{result.highlighted_text}</p>
      )}
    </div>
  );
}

// ── Tabular decision view ──
function formatValue(value) {
  if (value === null || value === undefined || value === "") return "Not provided";
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(3);
  return String(value);
}

function ContributionRow({ contribution, maxImpact }) {
  const impact = Number(contribution.shap_value) || 0;
  const helpsPrediction = impact >= 0;
  const width = maxImpact ? Math.max((Math.abs(impact) / maxImpact) * 100, 3) : 0;

  return (
    <div className="grid grid-cols-[minmax(0,1fr)_minmax(88px,1.15fr)] items-center gap-3">
      <div className="min-w-0">
        <p className="truncate text-xs font-semibold text-slate-700">{contribution.feature}</p>
        <p className="truncate text-xs text-slate-500" title={formatValue(contribution.value)}>
          Value: {formatValue(contribution.value)}
        </p>
      </div>
      <div className="flex items-center gap-1.5" title={`Contribution: ${impact.toFixed(4)}`}>
        {!helpsPrediction && <div className="h-2 flex-1 rounded-l-full bg-slate-100 overflow-hidden flex justify-end">
          <div className="h-full rounded-l-full bg-rose-400" style={{ width: `${width}%` }} />
        </div>}
        <div className="h-4 w-px shrink-0 bg-slate-300" />
        {helpsPrediction && <div className="h-2 flex-1 rounded-r-full bg-slate-100 overflow-hidden">
          <div className="h-full rounded-r-full bg-emerald-500" style={{ width: `${width}%` }} />
        </div>}
      </div>
    </div>
  );
}

function DecisionView({ result }) {
  const positive = result.top_positive || [];
  const negative = result.top_negative || [];
  const contributions = [...positive, ...negative];
  const maxImpact = Math.max(...contributions.map((item) => Math.abs(Number(item.shap_value) || 0)), 0);

  return (
    <div className="rounded-xl border border-sky-100 bg-white p-4 shadow-sm space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.14em] text-sky-700">Decision drivers</p>
          <p className="mt-0.5 text-sm text-slate-600">What moved this prediction in each direction</p>
        </div>
        <span className="text-xs font-mono text-slate-500 bg-slate-100 px-2 py-0.5 rounded">
          {result.method || "shap"}
        </span>
      </div>

      <div className="rounded-lg bg-sky-50 px-3 py-2.5">
        <p className="text-xs font-medium text-sky-800">Model prediction</p>
        <p className="text-lg font-bold text-slate-900">{result.predicted_label}</p>
      </div>

      {contributions.length > 0 ? (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="rounded-md border border-emerald-100 bg-emerald-50 p-2">
              <p className="font-semibold text-emerald-800">Supports this prediction</p>
              <p className="mt-0.5 text-emerald-700">Green bars push toward {result.predicted_label}.</p>
            </div>
            <div className="rounded-md border border-rose-100 bg-rose-50 p-2">
              <p className="font-semibold text-rose-800">Pushes against it</p>
              <p className="mt-0.5 text-rose-700">Red bars pull away from it.</p>
            </div>
          </div>

          <div className="space-y-2.5">
            {positive.map((contribution) => (
              <ContributionRow key={`positive-${contribution.feature}`} contribution={contribution} maxImpact={maxImpact} />
            ))}
            {negative.map((contribution) => (
              <ContributionRow key={`negative-${contribution.feature}`} contribution={contribution} maxImpact={maxImpact} />
            ))}
          </div>
        </div>
      ) : (
        <p className="text-sm text-slate-600">No feature-level contributions were returned for this prediction.</p>
      )}

      <p className="border-t border-slate-100 pt-3 text-xs leading-relaxed text-slate-500">
        Bar length shows relative influence for this one prediction, not feature importance across the whole dataset.
      </p>
    </div>
  );
}

// ── Loading / Error helpers ──
function LoadingSkeleton() {
  return (
    <div className="rounded-lg border border-gray-200 p-4 animate-pulse space-y-2">
      <div className="h-3 bg-gray-200 rounded w-1/4" />
      <div className="h-24 bg-gray-200 rounded" />
      <div className="h-3 bg-gray-200 rounded w-1/3" />
    </div>
  );
}

function ErrorCard({ message }) {
  return (
    <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
      {message}
    </div>
  );
}

// ── Main dispatcher ──
const LocalExplanationToolUI = makeAssistantToolUI({
  toolName: "get_local_explanation",
  render: ({ args, result }) => {
    const normalizedResult = normalizeResult(result);
    if (!normalizedResult) return <LoadingSkeleton />;
    if (normalizedResult.error) return <ErrorCard message={normalizedResult.error} />;

    // Dispatch by modality based on result shape
    if (normalizedResult.heatmap_b64 || normalizedResult.overlay_b64) {
      return <GradCamView result={normalizedResult} />;
    }
    if (normalizedResult.tokens || normalizedResult.highlighted_text) {
      return <TextView result={normalizedResult} />;
    }
    return <DecisionView result={normalizedResult} />;
  },
});

export default LocalExplanationToolUI;
