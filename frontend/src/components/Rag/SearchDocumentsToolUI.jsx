import { parseSearchResult } from "./parseSearchResult.js";

/** Passages returned by the `search_documents` tool, numbered as the agent cites them. */
function CitationCard({ query, result }) {
  const parsed = parseSearchResult(result);

  return (
    <div className="my-2 rounded-lg border border-border bg-card p-3 text-xs">
      <div className="mb-2 flex items-center justify-between gap-2">
        <p className="min-w-0 truncate font-semibold text-foreground">
          Documents{query ? `: “${query}”` : ""}
        </p>
        {parsed.mode && (
          <span className="shrink-0 rounded-sm bg-muted px-1.5 py-0.5 text-[10px] text-muted-foreground">
            {parsed.mode}
          </span>
        )}
      </div>

      {parsed.error && <p className="text-red-600 dark:text-red-400">{parsed.error}</p>}

      {!parsed.error && parsed.passages.length === 0 && (
        <p className="italic text-muted-foreground/70">No passages matched.</p>
      )}

      {parsed.passages.length > 0 && (
        <ol className="space-y-2">
          {parsed.passages.map((passage) => (
            <li
              key={passage.number}
              className="rounded-md border border-border/50 p-2"
            >
              <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
                <span className="font-semibold text-blue-600 dark:text-blue-400">
                  [{passage.number}]
                </span>
                <span className="font-medium text-foreground">{passage.source}</span>
                {passage.section && (
                  <span className="text-muted-foreground">§ {passage.section}</span>
                )}
                <span className="text-[10px] text-muted-foreground/70">
                  chars {passage.start}–{passage.end}
                </span>
              </div>
              <p className="mt-1 max-h-40 overflow-y-auto whitespace-pre-wrap text-muted-foreground">
                {passage.text}
              </p>
            </li>
          ))}
        </ol>
      )}

      {parsed.note && (
        <p className="mt-2 text-[10px] italic text-muted-foreground/70">{parsed.note}</p>
      )}
    </div>
  );
}

const SearchDocumentsToolUI = {
  type: "backend",
  render: ({ args, result }) => {
    if (!result) {
      return (
        <div className="my-2 rounded-lg border border-border bg-card p-3 text-xs text-muted-foreground/70">
          Searching documents…
        </div>
      );
    }
    const query = typeof args?.query === "string" ? args.query : "";
    return <CitationCard query={query} result={typeof result === "string" ? result : String(result)} />;
  },
};

export default SearchDocumentsToolUI;
