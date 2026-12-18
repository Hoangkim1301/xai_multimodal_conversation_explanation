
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

function formatCount(value) {
  return value != null ? String(value) : "Unknown";
}

function formatList(value) {
  if (Array.isArray(value) && value.length > 0) {
    return value.join(", ");
  }

  return "None";
}

const ModelInfoCardToolUI = {
  type: "backend",
  render: ({ result }) => {
    const data = normalizeResult(result);

    if (!data) {
      return (
        <div className="animate-pulse space-y-2 rounded-lg border border-border p-4">
          <div className="h-3 w-1/4 rounded-sm bg-border" />
          <div className="h-16 rounded-sm bg-border" />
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

    const classes = data.classes ?? data.target_classes ?? [];
    const nClasses = data.n_classes ?? classes.length ?? null;
    const featureCount = data.feature_count ?? data.featureCount ?? null;
    const modelName = data.name ?? data.model_name ?? data.modelName ?? "Unknown";
    const algorithm = data.algorithm ?? data.model_type ?? "Unknown";
    const framework = data.framework ?? "Unknown";
    const modelId = data.model_id ?? data.modelId ?? "Unknown";
    const modality = data.modality ?? data.model_used?.modality ?? "Unknown";
    const description = data.description ?? "";
    const trainingNotes = data.training_notes ?? data.trainingNotes ?? "";

    return (
      <div className="space-y-3 rounded-lg border border-border bg-card p-4">
        <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
          Model Information
        </p>

        <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
          <div>
                <span className="text-muted-foreground/70">Name</span>
                <p className="font-medium text-foreground">{modelName}</p>
          </div>
          <div>
                <span className="text-muted-foreground/70">Algorithm</span>
                <p className="font-medium text-foreground">{algorithm}</p>
          </div>
          {data.dataset_name && (
            <div>
              <span className="text-muted-foreground/70">Dataset</span>
              <p className="font-medium text-foreground">{data.dataset_name}</p>
            </div>
          )}
          <div>
                <span className="text-muted-foreground/70">Framework</span>
                <p className="font-medium text-foreground">{framework}</p>
          </div>
          <div>
                <span className="text-muted-foreground/70">Modality</span>
                <p className="font-medium text-foreground">{modality}</p>
          </div>
              <div>
                <span className="text-muted-foreground/70">Classes</span>
                <p className="line-clamp-3 wrap-anywhere font-medium text-foreground">
                  {nClasses != null ? `${nClasses} (${formatList(classes)})` : "Unknown"}
                </p>
          </div>
          <div>
                <span className="text-muted-foreground/70">Features</span>
                <p className="font-medium text-foreground">{formatCount(featureCount)}</p>
          </div>
          <div>
                <span className="text-muted-foreground/70">Model ID</span>
                <p className="font-mono text-[10px] font-medium text-foreground">{modelId}</p>
          </div>
        </div>

        {description && (
          <div className="border-t border-border/50 pt-2 text-xs text-muted-foreground">
            {description}
          </div>
        )}

        {trainingNotes && (
          <div className="border-t border-border/50 pt-2 text-xs text-muted-foreground">
            <span className="text-muted-foreground/70">Training: </span>
            {trainingNotes}
          </div>
        )}

        {data.model_card && (
          <details className="border-t border-border/50 pt-2 text-sm">
            <summary className="cursor-pointer">Model card</summary>
            <pre className="my-2 max-h-64 overflow-auto whitespace-pre-wrap wrap-break-word text-xs">
              {data.model_card}{data.model_card_truncated ? "…" : ""}
            </pre>
            <a className="underline" href={`/api/models/${encodeURIComponent(modelId)}/card`} download="README.md">
              Download full model card
            </a>
          </details>
        )}

        {!description && !trainingNotes && !data.model_card && (
          <div className="border-t border-border/50 pt-2 text-xs text-muted-foreground/70">
            No extra model notes were provided with this upload.
          </div>
        )}
      </div>
    );
  },
};

export default ModelInfoCardToolUI;
