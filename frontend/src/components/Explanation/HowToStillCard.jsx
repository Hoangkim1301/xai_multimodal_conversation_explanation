import { makeAssistantToolUI } from "@assistant-ui/react";
import { getDisplayableInputFeatures } from "../../utils/inputFeatures";
import { normalizeToolResult } from "../../utils/normalizeToolResult";

const HowToStillCardToolUI = makeAssistantToolUI({
  toolName: "explain_how_to_still_be_this",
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
        </div>
      );
    }

    const inputFeatures = getDisplayableInputFeatures(args?.instance);

    return (
      <div className="space-y-3 rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-900">
        <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
          Stability Analysis
        </p>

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

        <p className="text-sm text-gray-700 dark:text-gray-200">
          Current prediction:{" "}
          <span className="font-bold text-gray-800 dark:text-gray-100">{data.current_prediction}</span>
        </p>

        {data.stable_features?.length > 0 && (
          <div>
            <p className="mb-1.5 text-xs font-semibold text-green-600 dark:text-green-400">
              Stable features ({data.stable_features.length})
            </p>
            <div className="space-y-1">
              {data.stable_features.map((f) => (
                <div key={f.feature} className="rounded border border-green-100 bg-green-50 px-2 py-1 text-xs dark:border-green-800 dark:bg-green-950/40">
                  <span className="font-medium text-green-800 dark:text-green-300">{f.feature}</span>
                  <span className="text-green-600 dark:text-green-400"> = {f.original_value}</span>
                  <span className="text-green-400 dark:text-green-500"> (tolerance: &plusmn;{(f.tolerance * 100).toFixed(0)}%)</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {data.sensitive_features?.length > 0 && (
          <div>
            <p className="mb-1.5 text-xs font-semibold text-red-600 dark:text-red-400">
              Sensitive features ({data.sensitive_features.length})
            </p>
            <div className="space-y-1">
              {data.sensitive_features.map((f) => (
                <div key={f.feature} className="rounded border border-red-100 bg-red-50 px-2 py-1 text-xs dark:border-red-800 dark:bg-red-950/40">
                  <span className="font-medium text-red-800 dark:text-red-300">{f.feature}</span>
                  <span className="text-red-600 dark:text-red-400"> = {f.original_value}</span>
                  <span className="text-red-400 dark:text-red-500"> (flip rate: {(f.flip_rate * 100).toFixed(1)}%)</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {(!data.stable_features || data.stable_features.length === 0) &&
         (!data.sensitive_features || data.sensitive_features.length === 0) && (
          <p className="text-sm italic text-gray-400 dark:text-gray-500">No stability data.</p>
        )}
      </div>
    );
  },
});

export default HowToStillCardToolUI;
