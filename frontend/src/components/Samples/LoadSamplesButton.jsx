import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import { getModelScope, setModelScope } from "../../lib/modelScope";
import { listSamples, loadSamples } from "../../services/api";

/** Adds the sample models. Renders nothing where the deployment ships none. */
export default function LoadSamplesButton({ className = "" }) {
  const [available, setAvailable] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    listSamples()
      .then(({ samples }) => setAvailable(samples.some((sample) => !sample.loaded)))
      .catch(() => setAvailable(false));
  }, []);

  if (!available) return null;

  async function load() {
    setBusy(true);
    setError("");
    try {
      const { model_ids: added } = await loadSamples();
      // A new model is on, also when the user had switched others off.
      const scope = getModelScope();
      if (scope !== null) setModelScope([...scope, ...added]);
    } catch (loadError) {
      setError(loadError.message);
    }
    setBusy(false);
  }

  return (
    <div className={`flex flex-col items-center gap-1 ${className}`}>
      <button
        type="button"
        onClick={load}
        disabled={busy}
        className="flex items-center gap-2 rounded-lg border border-border bg-card px-3 py-1.5 text-xs font-medium text-foreground hover:bg-muted disabled:opacity-60"
      >
        {busy && (
          <Loader2 aria-hidden="true" className="size-3.5 animate-spin motion-reduce:animate-none" />
        )}
        {busy ? "Loading sample models..." : "Load sample models"}
      </button>
      {busy && (
        <p role="status" className="text-xs text-muted-foreground">
          This takes a few seconds.
        </p>
      )}
      {error && <p className="text-xs text-red-600 dark:text-red-400">{error}</p>}
    </div>
  );
}
