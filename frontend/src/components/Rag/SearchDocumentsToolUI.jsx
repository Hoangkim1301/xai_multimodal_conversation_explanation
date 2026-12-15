import { parseSearchResult } from "./parseSearchResult.js";

/** Passages returned by the `search_documents` tool, numbered as the agent cites them. */
function CitationCard({ query, result }) {
  const parsed = parseSearchResult(result);

  return (
    <div className="my-2 rounded-lg border border-line bg-surface p-3 text-xs">
      <div className="mb-2 flex items-center justify-between gap-2">
        <p className="min-w-0 truncate font-semibold text-strong">
          Documents{query ? `: “${query}”` : ""}
        </p>
        {parsed.mode && (
          <span className="shrink-0 rounded-sm bg-subtle px-1.5 py-0.5 text-[10px] text-muted">
            {parsed.mode}
          </span>
        )}
      </div>

      {parsed.error && <p className="text-red-600 dark:text-red-400">{parsed.error}</p>}

      {!parsed.error && parsed.passages.length === 0 && (
        <p className="italic text-faint">No passages matched.</p>
      )}

      {parsed.passages.length > 0 && (
        <ol className="space-y-2">
          {parsed.passages.map((passage) => (
            <li
              key={passage.number}
              className="rounded-md border border-line-soft p-2"
            >
              <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
                <span className="font-semibold text-blue-600 dark:text-blue-400">
                  [{passage.number}]
                </span>
                <span className="font-medium text-body">{passage.source}</span>
                {passage.section && (
                  <span className="text-muted">§ {passage.section}</span>
                )}
                <span className="text-[10px] text-faint">
                  chars {passage.start}–{passage.end}
                </span>
              </div>
              <p className="mt-1 max-h-40 overflow-y-auto whitespace-pre-wrap text-soft">
                {passage.text}
              </p>
            </li>
          ))}
        </ol>
      )}

      {parsed.note && (
        <p className="mt-2 text-[10px] italic text-faint">{parsed.note}</p>
      )}
    </div>
  );
}

const SearchDocumentsToolUI = {
  type: "backend",
  render: ({ args, result }) => {
    if (!result) {
      return (
        <div className="my-2 rounded-lg border border-line bg-surface p-3 text-xs text-faint">
          Searching documents…
        </div>
      );
    }
    const query = typeof args?.query === "string" ? args.query : "";
    return <CitationCard query={query} result={typeof result === "string" ? result : String(result)} />;
  },
};

export default SearchDocumentsToolUI;
