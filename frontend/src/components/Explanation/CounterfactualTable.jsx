import { makeAssistantToolUI } from "@assistant-ui/react";
import { normalizeToolResult } from "../../utils/normalizeToolResult";
import { getDisplayableInputFeatures } from "../../utils/inputFeatures";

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
                    {Object.entries(cf.feature_changes ?? {}).map(([feat, change]) => (
                      <tr key={feat} className="border-t border-gray-50 dark:border-gray-800">
                        <td className="px-3 py-1.5 font-medium text-gray-600 dark:text-gray-300">{feat}</td>
                        <td className="px-3 py-1.5 text-right text-gray-500 dark:text-gray-400">{change.original}</td>
                        <td className="px-3 py-1.5 text-right text-blue-600 dark:text-blue-400">{change.counterfactual}</td>
                        <td className="px-3 py-1.5 text-right text-gray-500 dark:text-gray-400">
                          {typeof change.difference === "number" && Number.isFinite(change.difference)
                            ? `${change.difference > 0 ? "+" : ""}${change.difference.toFixed(2)}`
                            : "—"}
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
