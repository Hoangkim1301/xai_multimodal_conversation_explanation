import { makeAssistantToolUI } from "@assistant-ui/react";
import PreprocessingNotice from "./PreprocessingNotice";
import { getDisplayableInputFeatures } from "../../utils/inputFeatures";
import { normalizeToolResult } from "../../utils/normalizeToolResult";

function InputFeatures({ instance }) {
  const features = getDisplayableInputFeatures(instance);

  if (!features.length) return null;

  return (
    <div className="border-b border-gray-100 pb-3 dark:border-gray-700">
      <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
        Input features
      </p>
      <dl className="mt-2 grid grid-cols-1 gap-1.5 sm:grid-cols-2">
        {features.map(([key, value]) => (
          <div
            key={key}
            className="min-w-0 rounded-md bg-gray-50 px-2 py-1 dark:bg-gray-800"
          >
            <dt className="truncate text-[11px] font-medium text-gray-500 dark:text-gray-400">
              {key}
            </dt>
            <dd className="break-words text-xs text-gray-700 dark:text-gray-200">
              {formatValue(value)}
            </dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

// ── Grad-CAM heatmap view ──
function GradCamView({ result, instance }) {
  const imageB64 = result.original_overlay_b64 || result.overlay_b64 || result.heatmap_b64 || null;
  const imageSrc = imageB64 ? `data:image/png;base64,${imageB64}` : null;
  const visualizationSpace = result.visualization_space === "original"
    ? "original image"
    : "model input";

  return (
    <div className="space-y-3 rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-900">
      <div className="flex items-center justify-between">
        <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
          get local explanation
        </p>
        <span className="rounded bg-gray-100 px-2 py-0.5 font-mono text-xs text-gray-400 dark:bg-gray-800 dark:text-gray-300">
          {result.method || "gefa"}
        </span>
      </div>

      <InputFeatures instance={instance} />

      <div className="space-y-0.5">
        <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
          Predicted label
        </p>
        <p className="text-lg font-bold text-blue-700 dark:text-blue-300">{result.predicted_label}</p>
      </div>

      <PreprocessingNotice result={result} visualization />

      {imageSrc && (
        <div className="flex justify-center">
          <img
            src={imageSrc}
            alt={`${result.method || "gefa"} attribution heatmap overlay in ${visualizationSpace}`}
            className="max-w-full rounded-lg border border-gray-200 dark:border-gray-700"
            style={{ maxHeight: 300 }}
          />
        </div>
      )}

      {result.top_regions?.length > 0 && (
        <details className="rounded-md border border-gray-100 bg-gray-50 p-2 dark:border-gray-700 dark:bg-gray-800">
          <summary className="cursor-pointer text-xs text-gray-400 hover:text-gray-600 dark:text-gray-400 dark:hover:text-gray-200">
            Top attention regions ({result.top_regions.length})
          </summary>
          <div className="mt-1 space-y-1 text-xs text-gray-600 dark:text-gray-300">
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
function TextView({ result, instance }) {
  const tokens = result.tokens || [];
  const weights = result.weights || [];

  return (
    <div className="space-y-3 rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-900">
      <div className="flex items-center justify-between">
        <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
          get local explanation
        </p>
        <span className="rounded bg-gray-100 px-2 py-0.5 font-mono text-xs text-gray-400 dark:bg-gray-800 dark:text-gray-300">
          {result.method || "lime"}
        </span>
      </div>

      <InputFeatures instance={instance} />

      <div className="space-y-0.5">
        <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
          Predicted label
        </p>
        <p className="text-lg font-bold text-blue-700 dark:text-blue-300">{result.predicted_label}</p>
      </div>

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
        <p className="font-mono text-sm text-gray-600 dark:text-gray-300">{result.highlighted_text}</p>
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
        <p className="truncate text-xs font-semibold text-slate-700 dark:text-slate-200">{contribution.feature}</p>
        <p className="truncate text-xs text-slate-500 dark:text-slate-400" title={formatValue(contribution.value)}>
          Value: {formatValue(contribution.value)}
        </p>
      </div>
      <div className="flex items-center gap-1.5" title={`Contribution: ${impact.toFixed(4)}`}>
        {!helpsPrediction && <div className="h-2 flex-1 overflow-hidden rounded-l-full bg-slate-100 dark:bg-slate-700 flex justify-end">
          <div className="h-full rounded-l-full bg-rose-400" style={{ width: `${width}%` }} />
        </div>}
        <div className="h-4 w-px shrink-0 bg-slate-300 dark:bg-slate-500" />
        {helpsPrediction && <div className="h-2 flex-1 overflow-hidden rounded-r-full bg-slate-100 dark:bg-slate-700">
          <div className="h-full rounded-r-full bg-emerald-500" style={{ width: `${width}%` }} />
        </div>}
      </div>
    </div>
  );
}

function DecisionView({ result, instance }) {
  const positive = result.top_positive || [];
  const negative = result.top_negative || [];
  const contributions = [...positive, ...negative];
  const maxImpact = Math.max(...contributions.map((item) => Math.abs(Number(item.shap_value) || 0)), 0);

  return (
    <div className="space-y-4 rounded-xl border border-sky-100 bg-white p-4 shadow-sm dark:border-sky-900 dark:bg-slate-900">
      <div className="flex items-center justify-between">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.14em] text-sky-700 dark:text-sky-300">
            get local explanation
          </p>
          <p className="mt-0.5 text-sm text-slate-600 dark:text-slate-300">
            What moved this prediction in each direction
          </p>
        </div>
        <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-xs text-slate-500 dark:bg-slate-800 dark:text-slate-300">
          {result.method || "shap"}
        </span>
      </div>

      <InputFeatures instance={instance} />

      <div className="rounded-lg bg-sky-50 px-3 py-2.5 dark:bg-sky-950/40">
        <p className="text-xs font-medium text-sky-800 dark:text-sky-200">Predicted label</p>
        <p className="text-lg font-bold text-slate-900 dark:text-slate-100">{result.predicted_label}</p>
      </div>

      {contributions.length > 0 ? (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="rounded-md border border-emerald-100 bg-emerald-50 p-2 dark:border-emerald-800 dark:bg-emerald-950/40">
              <p className="font-semibold text-emerald-800 dark:text-emerald-200">Supports this prediction</p>
              <p className="mt-0.5 text-emerald-700 dark:text-emerald-300">Green bars push toward {result.predicted_label}.</p>
            </div>
            <div className="rounded-md border border-rose-100 bg-rose-50 p-2 dark:border-rose-800 dark:bg-rose-950/40">
              <p className="font-semibold text-rose-800 dark:text-rose-200">Pushes against it</p>
              <p className="mt-0.5 text-rose-700 dark:text-rose-300">Red bars pull away from it.</p>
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
        <p className="text-sm text-slate-600 dark:text-slate-300">No feature-level contributions were returned for this prediction.</p>
      )}

      <p className="border-t border-slate-100 pt-3 text-xs leading-relaxed text-slate-500 dark:border-slate-700 dark:text-slate-400">
        Bar length shows relative influence for this one prediction, not feature importance across the whole dataset.
      </p>
    </div>
  );
}

// ── Loading / Error helpers ──
function LoadingSkeleton() {
  return (
    <div className="animate-pulse space-y-2 rounded-lg border border-gray-200 p-4 dark:border-gray-700">
      <div className="h-3 w-1/4 rounded bg-gray-200 dark:bg-gray-700" />
      <div className="h-24 rounded bg-gray-200 dark:bg-gray-700" />
      <div className="h-3 w-1/3 rounded bg-gray-200 dark:bg-gray-700" />
    </div>
  );
}

function ErrorCard({ message, raw }) {
  return (
    <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700 dark:border-red-800 dark:bg-red-950/40 dark:text-red-300">
      {message}
      {raw && <pre className="mt-2 whitespace-pre-wrap break-words text-xs">{raw}</pre>}
    </div>
  );
}

// ── Main dispatcher ──
const LocalExplanationToolUI = makeAssistantToolUI({
  toolName: "get_local_explanation",
  render: ({ args, result }) => {
    const normalizedResult = normalizeToolResult(result);
    if (!normalizedResult) return <LoadingSkeleton />;
    if (normalizedResult.error) {
      return <ErrorCard message={normalizedResult.error} raw={normalizedResult.raw} />;
    }

    // Dispatch by modality based on result shape
    if (normalizedResult.heatmap_b64 || normalizedResult.overlay_b64) {
      return <GradCamView result={normalizedResult} instance={args?.instance} />;
    }
    if (normalizedResult.tokens || normalizedResult.highlighted_text) {
      return <TextView result={normalizedResult} instance={args?.instance} />;
    }
    return <DecisionView result={normalizedResult} instance={args?.instance} />;
  },
});

export default LocalExplanationToolUI;
