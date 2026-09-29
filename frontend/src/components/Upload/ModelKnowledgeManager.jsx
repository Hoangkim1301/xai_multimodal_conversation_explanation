import { useEffect, useState } from "react";
import {
  deleteModelKnowledge,
  listModelKnowledge,
  uploadModelKnowledge,
} from "../../services/api";

const MAX_DOCUMENT_BYTES = 1024 * 1024;

export default function ModelKnowledgeManager({ modelId }) {
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    listModelKnowledge(modelId)
      .then((result) => {
        if (!cancelled) setDocuments(result.documents);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message || "Could not load model documents.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [modelId, refreshKey]);

  async function handleUpload(event) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;

    if (!/\.(md|txt)$/i.test(file.name)) {
      setError("Choose a Markdown (.md) or text (.txt) document.");
      return;
    }
    if (file.size > MAX_DOCUMENT_BYTES) {
      setError("Each document must be no larger than 1 MiB.");
      return;
    }

    setBusy(true);
    setError("");
    try {
      await uploadModelKnowledge(modelId, file);
      setRefreshKey((value) => value + 1);
    } catch (err) {
      setError(err.message || "Could not upload the document.");
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete(filename) {
    setBusy(true);
    setError("");
    try {
      await deleteModelKnowledge(modelId, filename);
      setRefreshKey((value) => value + 1);
    } catch (err) {
      setError(err.message || "Could not remove the document.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mt-2 space-y-2 border-t border-gray-100 pt-2 dark:border-gray-800">
      <p className="text-[11px] text-gray-500 dark:text-gray-400">
        Model documents (.md/.txt), up to 1 MiB each and 20 per model.
      </p>
      <label className="inline-flex cursor-pointer items-center rounded border border-gray-200 px-2 py-1 text-[11px] text-gray-600 hover:border-blue-300 dark:border-gray-700 dark:text-gray-300">
        Add document
        <input
          aria-label="Add model document"
          type="file"
          accept=".md,.txt"
          className="sr-only"
          disabled={busy}
          onChange={handleUpload}
        />
      </label>
      {error && (
        <p role="alert" className="text-[11px] text-red-600 dark:text-red-400">
          {error}
        </p>
      )}
      {loading ? (
        <p className="text-[11px] text-gray-400">Loading documents…</p>
      ) : documents.length === 0 ? (
        <p className="text-[11px] italic text-gray-400">No model documents uploaded.</p>
      ) : (
        <ul className="space-y-1">
          {documents.map((filename) => (
            <li key={filename} className="flex items-center justify-between gap-2">
              <span className="truncate text-[11px] text-gray-600 dark:text-gray-300">
                {filename}
              </span>
              <button
                type="button"
                onClick={() => handleDelete(filename)}
                disabled={busy}
                className="shrink-0 text-[11px] text-red-500 hover:text-red-700 disabled:opacity-40"
              >
                Remove
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
