function formatElapsed(seconds) {
  const minutes = Math.floor(seconds / 60);
  return minutes > 0 ? `${minutes}m ${seconds % 60}s` : `${seconds}s`;
}

/**
 * Lets the user pick the LLM served by the cluster's single GPU. Switching
 * unloads one model and loads the next (minutes), so it applies to everyone
 * and the chat is blocked until the new model is ready. Renders nothing when
 * the deployment has no model controller. State comes from useClusterLlm().
 */
export default function LlmSwitcher({ cluster }) {
  const { status, loading, submitting, requestError, select } = cluster;

  if (!status) return null;

  function handleChange(event) {
    const id = event.target.value;
    if (!id || id === status.active) return;
    const label = status.models.find((model) => model.id === id)?.label ?? id;
    const confirmed = window.confirm(
      `Switch the LLM to ${label}?\n\nThis takes a few minutes, applies to everyone using ` +
        "this server, and chat is unavailable until the model has loaded.",
    );
    if (confirmed) select(id);
  }

  const target = status.models.find((model) => model.id === status.target);
  const active = status.models.find((model) => model.id === status.active);
  const errorMessage = status.state === "error" ? status.error : requestError;

  return (
    <div className="mb-4 border-b border-border/50 pb-4 text-sm text-foreground">
      <label
        className="mb-1 block text-xs font-medium text-muted-foreground"
        htmlFor="llm-select"
      >
        Language model
      </label>
      <select
        id="llm-select"
        value={status.active ?? ""}
        disabled={loading || submitting}
        onChange={handleChange}
        className="w-full rounded-md border border-border bg-white px-2 py-1.5 text-xs disabled:opacity-60 dark:bg-gray-800"
      >
        {!status.active && <option value="">No model loaded</option>}
        {status.models.map((model) => (
          <option key={model.id} value={model.id}>
            {model.label}
          </option>
        ))}
      </select>
      {active && !loading && (
        <p className="mt-1 text-[11px] text-muted-foreground/70">{active.description}</p>
      )}
      {loading && (
        <p role="status" className="mt-1 text-[11px] text-amber-600 dark:text-amber-400">
          Loading {target?.label ?? "model"}… {formatElapsed(status.elapsed_seconds ?? 0)}
        </p>
      )}
      {errorMessage && (
        <p role="alert" className="mt-1 text-[11px] text-red-600 dark:text-red-400">
          {errorMessage}
        </p>
      )}
    </div>
  );
}
