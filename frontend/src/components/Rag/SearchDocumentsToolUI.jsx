import { makeAssistantToolUI } from "@assistant-ui/react";
import { parseSearchResult } from "./parseSearchResult.js";

/** Passages returned by the `search_documents` tool, numbered as the agent cites them. */
function CitationCard({ query, result }) {
  const parsed = parseSearchResult(result);

  return (
    <div className="my-2 rounded-lg border border-gray-200 bg-white p-3 text-xs dark:border-gray-700 dark:bg-gray-900">
      <div className="mb-2 flex items-center justify-between gap-2">
        <p className="min-w-0 truncate font-semibold text-gray-800 dark:text-gray-100">
          Documents{query ? `: “${query}”` : ""}
        </p>
        {parsed.mode && (
          <span className="shrink-0 rounded bg-gray-100 px-1.5 py-0.5 text-[10px] text-gray-500 dark:bg-gray-800 dark:text-gray-400">
            {parsed.mode}
          </span>
        )}
      </div>

      {parsed.error && <p className="text-red-600 dark:text-red-400">{parsed.error}</p>}

      {!parsed.error && parsed.passages.length === 0 && (
        <p className="italic text-gray-400 dark:text-gray-500">No passages matched.</p>
      )}

      {parsed.passages.length > 0 && (
        <ol className="space-y-2">
          {parsed.passages.map((passage) => (
            <li
              key={passage.number}
              className="rounded-md border border-gray-100 p-2 dark:border-gray-800"
            >
              <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
                <span className="font-semibold text-blue-600 dark:text-blue-400">
                  [{passage.number}]
                </span>
                <span className="font-medium text-gray-700 dark:text-gray-200">{passage.source}</span>
                {passage.section && (
                  <span className="text-gray-500 dark:text-gray-400">§ {passage.section}</span>
                )}
                <span className="text-[10px] text-gray-400 dark:text-gray-500">
                  chars {passage.start}–{passage.end}
                </span>
              </div>
              <p className="mt-1 max-h-40 overflow-y-auto whitespace-pre-wrap text-gray-600 dark:text-gray-300">
                {passage.text}
              </p>
            </li>
          ))}
        </ol>
      )}

      {parsed.note && (
        <p className="mt-2 text-[10px] italic text-gray-400 dark:text-gray-500">{parsed.note}</p>
      )}
    </div>
  );
}

const SearchDocumentsToolUI = makeAssistantToolUI({
  toolName: "search_documents",
  render: ({ args, result }) => {
    if (!result) {
      return (
        <div className="my-2 rounded-lg border border-gray-200 bg-white p-3 text-xs text-gray-400 dark:border-gray-700 dark:bg-gray-900 dark:text-gray-500">
          Searching documents…
        </div>
      );
    }
    const query = typeof args?.query === "string" ? args.query : "";
    return <CitationCard query={query} result={typeof result === "string" ? result : String(result)} />;
  },
});

export default SearchDocumentsToolUI;
