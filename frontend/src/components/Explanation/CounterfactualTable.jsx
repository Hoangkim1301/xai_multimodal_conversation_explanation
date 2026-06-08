import { makeAssistantToolUI } from "@assistant-ui/react";

const CounterfactualTableToolUI = makeAssistantToolUI({
  toolName: "explain_how_to_be_that",
  render: ({ args, result }) => {
    if (!result) {
      return (
        <div className="rounded-lg border border-gray-200 p-4 animate-pulse space-y-2">
          <div className="h-3 bg-gray-200 rounded w-1/3" />
          <div className="h-20 bg-gray-200 rounded" />
        </div>
      );
    }

    if (result.error) {
      return (
        <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
          {result.error}
        </div>
      );
    }

    return (
      <div className="rounded-lg border border-gray-200 bg-white p-4 space-y-3">
        <div className="flex items-center justify-between">
          <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
            Counterfactual Explanation
          </p>
          <span className="text-xs font-mono text-gray-400 bg-gray-100 px-2 py-0.5 rounded">
            {result.method}
          </span>
        </div>

        <div className="flex gap-4 text-sm">
          <div>
            <span className="text-gray-400">Current:</span>{" "}
            <span className="font-bold text-gray-700">{result.original_prediction}</span>
          </div>
          <div>
            <span className="text-gray-400">Target:</span>{" "}
            <span className="font-bold text-blue-700">{result.target_label}</span>
          </div>
        </div>

        {result.warning && (
          <div className="text-xs text-amber-600 bg-amber-50 border border-amber-200 rounded px-3 py-2">
            {result.warning}
          </div>
        )}

        {result.counterfactuals?.length > 0 ? (
          <div className="space-y-3">
            {result.counterfactuals.map((cf, i) => (
              <div key={i} className="border border-gray-100 rounded-lg overflow-hidden">
                <div className="bg-gray-50 px-3 py-1.5 text-xs font-medium text-gray-500">
                  Scenario {i + 1} &rarr; {cf.predicted_label}
                </div>
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-t border-gray-100 bg-gray-50/50">
                      <th className="text-left px-3 py-1.5 font-medium text-gray-400">Feature</th>
                      <th className="text-right px-3 py-1.5 font-medium text-gray-400">Original</th>
                      <th className="text-right px-3 py-1.5 font-medium text-gray-400">Changed to</th>
                      <th className="text-right px-3 py-1.5 font-medium text-gray-400">Diff</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(cf.feature_changes).map(([feat, change]) => (
                      <tr key={feat} className="border-t border-gray-50">
                        <td className="px-3 py-1.5 font-medium text-gray-600">{feat}</td>
                        <td className="px-3 py-1.5 text-right text-gray-500">{change.original}</td>
                        <td className="px-3 py-1.5 text-right text-blue-600">{change.counterfactual}</td>
                        <td className="px-3 py-1.5 text-right text-gray-500">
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
          <p className="text-sm text-gray-500 italic">No counterfactuals found.</p>
        )}
      </div>
    );
  },
});

export default CounterfactualTableToolUI;
