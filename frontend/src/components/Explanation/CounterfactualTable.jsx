import { makeAssistantToolUI } from "@assistant-ui/react";
import PreprocessingNotice from "./PreprocessingNotice";
import { normalizeToolResult } from "../../utils/normalizeToolResult";
import { getDisplayableInputFeatures } from "../../utils/inputFeatures";

const ACTION_BADGE_STYLES = {
  replace: "bg-indigo-100 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300",
  add: "bg-emerald-100 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300",
  remove: "bg-amber-100 text-amber-700 dark:bg-amber-950/60 dark:text-amber-300",
};

function formatPercent(prob) {
  if (typeof prob !== "number" || Number.isNaN(prob)) return "—";
  return `${(prob * 100).toFixed(1)}%`;
}

function formatVariantTitle(method) {
  if (method === "v_cece_vlm") return "Visual Counterfactual Explanation (V-CECE-VLM)";
  if (method === "v_cece_repro") return "Visual Counterfactual Explanation (V-CECE Repro)";
  if (method === "v_cece_attribution") return "Visual Counterfactual Explanation (V-CECE + GEFA)";
  return "Visual Counterfactual Explanation (V-CECE)";
}

function ImageCounterfactualView({ data }) {
  const plan = data.conceptual_edits || {};
  const sourceConcepts = plan.source_concepts || [];
  const targetConcepts = plan.target_concepts || [];
  const substitutions = plan.substitutions || [];
  const additions = plan.additions || [];
  const removals = plan.removals || [];
  const steps = data.edit_steps || [];
  const plannedEdits = data.planned_edits || [];
  const verified = data.counterfactuals?.[0] || null;
  const origSrc = data.original_image_b64
    ? `data:image/png;base64,${data.original_image_b64}`
    : null;
  const finalStep = verified || steps[steps.length - 1] || null;
  const finalSrc = finalStep?.image_b64
    ? `data:image/png;base64,${finalStep.image_b64}`
    : null;

  return (
    <div className="space-y-4 rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-900">
      <div className="flex items-center justify-between gap-2">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
            {formatVariantTitle(data.method || "v_cece_vlm")}
          </p>
          <p className="text-[11px] text-gray-400 dark:text-gray-500">
            {plan.concept_extraction_source === "vlm"
              ? "VLM concept extraction, WordNet shortest-path Hungarian matching & step-by-step visual edits"
              : "WordNet shortest-path Hungarian conceptual matching & step-by-step visual edits"}
          </p>
        </div>
        <span className="rounded bg-gray-100 px-2 py-0.5 font-mono text-xs text-gray-500 dark:bg-gray-800 dark:text-gray-400">
          {data.method || "v_cece_vlm"}
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-4 text-sm">
        <div>
          <span className="text-gray-400 dark:text-gray-500">Current:</span>{" "}
          <span className="font-bold text-gray-700 dark:text-gray-200">
            {data.original_prediction}
          </span>{" "}
          {typeof data.original_probability === "number" && (
            <span className="text-xs text-gray-400">
              ({formatPercent(data.original_probability)})
            </span>
          )}
        </div>
        <div>
          <span className="text-gray-400 dark:text-gray-500">Target:</span>{" "}
          <span className="font-bold text-blue-700 dark:text-blue-300">
            {data.target_label}
          </span>{" "}
          {typeof data.target_probability_before === "number" && (
            <span className="text-xs text-gray-400">
              (before: {formatPercent(data.target_probability_before)}
              {finalStep && typeof finalStep.target_probability === "number"
                ? ` → after: ${formatPercent(finalStep.target_probability)}`
                : ""})
            </span>
          )}
        </div>
        {verified ? (
          <span className="rounded-full bg-emerald-100 px-2.5 py-0.5 text-xs font-medium text-emerald-800 dark:bg-emerald-950/60 dark:text-emerald-300">
            Flipped in step {verified.step}
          </span>
        ) : (
          data.counterfactual_status === "no_candidate_found" && (
            <span className="rounded-full bg-amber-100 px-2.5 py-0.5 text-xs font-medium text-amber-800 dark:bg-amber-950/60 dark:text-amber-300">
              Label not flipped
            </span>
          )
        )}
      </div>

      <PreprocessingNotice result={data} visualization />

      {(origSrc || finalSrc) && (
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          {origSrc && (
            <div className="rounded-lg border border-gray-100 bg-gray-50 p-2.5 text-center dark:border-gray-800 dark:bg-gray-950">
              <p className="mb-1.5 text-xs font-medium text-gray-500 dark:text-gray-400">
                Original ({data.original_prediction})
              </p>
              <img
                src={origSrc}
                alt={`Original classified as ${data.original_prediction}`}
                className="mx-auto max-h-48 rounded border border-gray-200 dark:border-gray-700"
              />
            </div>
          )}
          {finalSrc && (
            <div className="rounded-lg border border-blue-100 bg-blue-50/30 p-2.5 text-center dark:border-blue-900/50 dark:bg-blue-950/20">
              <p className="mb-1.5 text-xs font-medium text-blue-700 dark:text-blue-300">
                {verified
                  ? `Counterfactual (${verified.predicted_label}, ${formatPercent(verified.target_probability)})`
                  : `Best Edited Candidate (${finalStep.predicted_label}, ${formatPercent(finalStep.target_probability)})`}
              </p>
              <img
                src={finalSrc}
                alt={`Edited candidate classified as ${finalStep.predicted_label}`}
                className="mx-auto max-h-48 rounded border border-gray-200 dark:border-gray-700"
              />
            </div>
          )}
        </div>
      )}

      {(sourceConcepts.length > 0 || targetConcepts.length > 0) && (
        <div className="grid grid-cols-1 gap-2 text-xs sm:grid-cols-2">
          {sourceConcepts.length > 0 && (
            <div className="rounded border border-gray-100 bg-gray-50/60 p-2 dark:border-gray-800 dark:bg-gray-950/40">
              <span className="font-semibold text-gray-500 dark:text-gray-400">
                Source Concepts ({data.original_prediction}):
              </span>{" "}
              <span className="text-gray-700 dark:text-gray-300">
                {sourceConcepts.join(", ")}
              </span>
            </div>
          )}
          {targetConcepts.length > 0 && (
            <div className="rounded border border-gray-100 bg-gray-50/60 p-2 dark:border-gray-800 dark:bg-gray-950/40">
              <span className="font-semibold text-gray-500 dark:text-gray-400">
                Target Concepts ({data.target_label}):
              </span>{" "}
              <span className="text-gray-700 dark:text-gray-300">
                {targetConcepts.join(", ")}
              </span>
            </div>
          )}
        </div>
      )}

      {(substitutions.length > 0 || additions.length > 0 || removals.length > 0) && (
        <div className="rounded-lg border border-gray-100 bg-gray-50/70 p-3 dark:border-gray-800 dark:bg-gray-950/60">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
              Optimal Conceptual Edits (Hungarian Matching)
            </p>
            {typeof plan.total_cost === "number" && (
              <span className="font-mono text-[11px] text-gray-400 dark:text-gray-500">
                semantic cost: {plan.total_cost.toFixed(2)} | ordering:{" "}
                {data.ordering_strategy || "global_local"}
              </span>
            )}
          </div>
          <div className="mt-2 flex flex-wrap gap-1.5 text-xs">
            {substitutions.map((sub, i) => (
              <span
                key={`sub-${i}`}
                className="rounded-md bg-indigo-50 px-2 py-1 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300"
                title={`WordNet distance: ${sub.cost}`}
              >
                {sub.from} &rarr; <strong>{sub.to}</strong>
              </span>
            ))}
            {additions.map((add, i) => (
              <span
                key={`add-${i}`}
                className="rounded-md bg-emerald-50 px-2 py-1 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300"
              >
                + {add}
              </span>
            ))}
            {removals.map((rem, i) => (
              <span
                key={`rem-${i}`}
                className="rounded-md bg-amber-50 px-2 py-1 text-amber-700 dark:bg-amber-950/60 dark:text-amber-300"
              >
                &minus; {rem}
              </span>
            ))}
          </div>
        </div>
      )}

      {steps.length > 0 && (
        <div className="space-y-2">
          <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
            Step-by-Step Edit Trajectory ({steps.length})
          </p>
          {steps.map((step) => {
            const badgeStyle =
              ACTION_BADGE_STYLES[step.action] ||
              "bg-gray-100 text-gray-700 dark:bg-gray-800 dark:text-gray-300";
            return (
              <div
                key={step.step}
                className="flex flex-col gap-3 rounded-lg border border-gray-100 p-3 sm:flex-row sm:items-center sm:justify-between dark:border-gray-800"
              >
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-xs font-semibold text-gray-500 dark:text-gray-400">
                      Step {step.step}
                    </span>
                    <span className={`rounded px-1.5 py-0.5 text-[11px] font-medium uppercase ${badgeStyle}`}>
                      {step.action}
                    </span>
                    <span className="text-xs font-medium text-gray-700 dark:text-gray-200">
                      {step.description}
                    </span>
                  </div>
                  <p className="text-xs text-gray-500 dark:text-gray-400">
                    Prediction:{" "}
                    <strong className="text-gray-700 dark:text-gray-200">
                      {step.predicted_label}
                    </strong>{" "}
                    &middot; Target ({data.target_label}) probability:{" "}
                    <strong className="text-blue-600 dark:text-blue-400">
                      {formatPercent(step.target_probability)}
                    </strong>{" "}
                    (&Delta;step:{" "}
                    {(step.step_confidence_gain ?? step.confidence_gain ?? 0) >= 0 ? "+" : ""}
                    {((step.step_confidence_gain ?? step.confidence_gain ?? 0) * 100).toFixed(1)} pp
                    {typeof step.cumulative_confidence_gain === "number"
                      ? `, Σcum: ${step.cumulative_confidence_gain >= 0 ? "+" : ""}${(step.cumulative_confidence_gain * 100).toFixed(1)} pp`
                      : ""})
                  </p>
                </div>
                <div className="flex shrink-0 items-center gap-2">
                  {step.mask_b64 && (
                    <img
                      src={`data:image/png;base64,${step.mask_b64}`}
                      alt={`Step ${step.step} concept mask`}
                      title="Localized edit mask"
                      className="h-12 w-12 rounded border border-gray-200 object-cover dark:border-gray-700"
                    />
                  )}
                  {step.image_b64 && (
                    <img
                      src={`data:image/png;base64,${step.image_b64}`}
                      alt={`Step ${step.step} edited image`}
                      title="Edited image"
                      className="h-12 w-12 rounded border border-gray-200 object-cover dark:border-gray-700"
                    />
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {steps.length === 0 && plannedEdits.length > 0 && (
        <div className="space-y-1.5 rounded-lg border border-gray-100 bg-gray-50/50 p-3 dark:border-gray-800 dark:bg-gray-950/40">
          <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
            Planned Conceptual Edit Sequence ({plannedEdits.length})
          </p>
          {plannedEdits.map((item, idx) => {
            const badgeStyle =
              ACTION_BADGE_STYLES[item.action] ||
              "bg-gray-100 text-gray-700 dark:bg-gray-800 dark:text-gray-300";
            return (
              <div key={idx} className="flex flex-wrap items-center gap-2 text-xs">
                <span className="font-mono text-gray-400">#{idx + 1}</span>
                <span className={`rounded px-1.5 py-0.5 text-[11px] font-medium uppercase ${badgeStyle}`}>
                  {item.action}
                </span>
                <span className="text-gray-700 dark:text-gray-200">{item.description}</span>
              </div>
            );
          })}
        </div>
      )}

      {data.error && (
        <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-300">
          {data.error}
        </div>
      )}

      {data.note && (
        <p className="text-xs text-gray-500 dark:text-gray-400">{data.note}</p>
      )}
    </div>
  );
}

const CounterfactualTableToolUI = makeAssistantToolUI({
  toolName: "explain_how_to_be_that",
  render: ({ args, result }) => {
    const data = normalizeToolResult(result);

    if (!data) {
      return (
        <div className="animate-pulse space-y-2 rounded-lg border border-gray-200 p-4 dark:border-gray-700">
          <div className="h-3 w-1/3 rounded bg-gray-200 dark:bg-gray-700" />
          <div className="h-20 rounded bg-gray-200 dark:bg-gray-700" />
        </div>
      );
    }

    const isImageCf =
      data.modality === "image" ||
      (typeof data.method === "string" && data.method.startsWith("v_cece"));

    if (isImageCf && (data.conceptual_edits || !data.error)) {
      return <ImageCounterfactualView data={data} />;
    }

    if (data.error) {
      return (
        <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700 dark:border-red-800 dark:bg-red-950/40 dark:text-red-300">
          {data.error}
          {data.raw && <pre className="mt-2 whitespace-pre-wrap break-words text-xs">{data.raw}</pre>}
        </div>
      );
    }

    const inputFeatures = getDisplayableInputFeatures(args?.instance);

    return (
      <div className="space-y-3 rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-900">
        <div className="flex items-center justify-between">
          <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
            Counterfactual Explanation
          </p>
          <span className="rounded bg-gray-100 px-2 py-0.5 font-mono text-xs text-gray-400 dark:bg-gray-800 dark:text-gray-500">
            {data.method}
          </span>
        </div>

        <div className="flex gap-4 text-sm">
          <div>
            <span className="text-gray-400 dark:text-gray-500">Current:</span>{" "}
            <span className="font-bold text-gray-700 dark:text-gray-200">{data.original_prediction}</span>
          </div>
          <div>
            <span className="text-gray-400 dark:text-gray-500">Target:</span>{" "}
            <span className="font-bold text-blue-700 dark:text-blue-300">{data.target_label}</span>
          </div>
        </div>

        {inputFeatures.length > 0 && (
          <div className="border-b border-gray-100 pb-3 dark:border-gray-700">
            <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
              Input features
            </p>
            <dl className="mt-2 grid grid-cols-1 gap-1.5 sm:grid-cols-2">
              {inputFeatures.map(([key, value]) => (
                <div
                  key={key}
                  className="min-w-0 rounded-md bg-gray-50 px-2 py-1 dark:bg-gray-800"
                >
                  <dt className="truncate text-[11px] font-medium text-gray-500 dark:text-gray-400">
                    {key}
                  </dt>
                  <dd className="break-words text-xs text-gray-700 dark:text-gray-200">
                    {String(value)}
                  </dd>
                </div>
              ))}
            </dl>
          </div>
        )}

        {data.warning && (
          <div className="rounded border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-600 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-300">
            {data.warning}
          </div>
        )}

        {data.counterfactuals?.length > 0 ? (
          <div className="space-y-3">
            {data.counterfactuals.map((cf, i) => (
              <div key={i} className="overflow-hidden rounded-lg border border-gray-100 dark:border-gray-800">
                <div className="bg-gray-50 px-3 py-1.5 text-xs font-medium text-gray-500 dark:bg-gray-950 dark:text-gray-400">
                  Scenario {i + 1} &rarr; {cf.predicted_label}
                </div>
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-t border-gray-100 bg-gray-50/50 dark:border-gray-800 dark:bg-gray-950/50">
                      <th className="px-3 py-1.5 text-left font-medium text-gray-400 dark:text-gray-500">Feature</th>
                      <th className="px-3 py-1.5 text-right font-medium text-gray-400 dark:text-gray-500">Original</th>
                      <th className="px-3 py-1.5 text-right font-medium text-gray-400 dark:text-gray-500">Changed to</th>
                      <th className="px-3 py-1.5 text-right font-medium text-gray-400 dark:text-gray-500">Diff</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(cf.feature_changes).map(([feat, change]) => (
                      <tr key={feat} className="border-t border-gray-50 dark:border-gray-800">
                        <td className="px-3 py-1.5 font-medium text-gray-600 dark:text-gray-300">{feat}</td>
                        <td className="px-3 py-1.5 text-right text-gray-500 dark:text-gray-400">{change.original}</td>
                        <td className="px-3 py-1.5 text-right text-blue-600 dark:text-blue-400">{change.counterfactual}</td>
                        <td className="px-3 py-1.5 text-right text-gray-500 dark:text-gray-400">
                          {change.difference > 0 ? "+" : ""}
                          {change.difference.toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ))}
          </div>
        ) : (
          <p className="text-sm italic text-gray-500 dark:text-gray-400">No counterfactuals found.</p>
        )}
      </div>
    );
  },
});

export default CounterfactualTableToolUI;
