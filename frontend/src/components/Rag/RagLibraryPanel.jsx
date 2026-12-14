import { useEffect, useRef, useState } from "react";
import { deleteRagDocument, listModels, listRagDocuments } from "../../services/api.js";
import { DOCUMENT_ACCEPT } from "./documentAttachmentAdapter.js";
import {
  cancelRagIndexing,
  confirmRagIndexing,
  dismissRagJob,
  RAG_FINISHED_STATUSES,
  startRagUpload,
} from "./ragJobs.js";
import { describeRagJob } from "./ragJobText.js";
import { useRagJobs } from "./useRagJobs.js";

const BUTTON_CLASS =
  "rounded border border-gray-200 px-1.5 py-0.5 text-[11px] text-gray-500 transition-colors hover:border-blue-300 hover:text-blue-600 disabled:opacity-40 dark:border-gray-700 dark:text-gray-400 dark:hover:border-blue-500 dark:hover:text-blue-400";

function JobRow({ job }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const finished = RAG_FINISHED_STATUSES.has(job.status);

  async function run(action) {
    setBusy(true);
    setError(null);
    try {
      await action();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="rounded-lg border border-gray-200 bg-white p-2 text-xs dark:border-gray-700 dark:bg-gray-900">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 flex-1">
          <p className="truncate font-semibold text-gray-800 dark:text-gray-100">{job.name}</p>
          <p
            className={`truncate ${job.status === "failed" || error ? "text-red-600 dark:text-red-400" : "text-gray-500 dark:text-gray-400"}`}
          >
            {error ?? describeRagJob(job)}
          </p>
        </div>
        <div className="flex shrink-0 items-center gap-1">
          {job.status === "awaiting_confirmation" && (
            <button type="button" disabled={busy} className={BUTTON_CLASS}
              onClick={() => run(() => confirmRagIndexing(job.jobId))}>
              Index
            </button>
          )}
          {(job.status === "awaiting_confirmation" || job.status === "queued" || job.status === "running") && (
            <button type="button" disabled={busy} className={BUTTON_CLASS}
              onClick={() => run(() => cancelRagIndexing(job.jobId))}>
              Cancel
            </button>
          )}
          {finished && (
            <button type="button" className={BUTTON_CLASS} onClick={() => dismissRagJob(job.jobId)}>
              Dismiss
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

/**
 * Library section of the Models dialog (RAG on only): upload with scope and estimate, the jobs
 * in progress, and the indexed documents with delete. Chat uploads show up here too.
 */
export default function RagLibraryPanel() {
  const { jobs, docsVersion } = useRagJobs();
  const [documents, setDocuments] = useState([]);
  const [models, setModels] = useState([]);
  const [scope, setScope] = useState("global");
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState(null);
  const inputRef = useRef(null);

  async function refreshDocuments() {
    try {
      setDocuments(await listRagDocuments());
      setError(null);
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => {
    refreshDocuments();
    listModels()
      .then((result) => setModels(result.models ?? []))
      .catch(() => setModels([]));
  }, []);

  useEffect(() => {
    if (docsVersion > 0) refreshDocuments();
  }, [docsVersion]);

  function scopeLabel(value) {
    if (value === "global") return "All models";
    const model = models.find((entry) => entry.model_id === value);
    return model ? `Model: ${model.name}` : value;
  }

  async function handleFile(event) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      await startRagUpload(file, scope);
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  }

  async function handleDelete(document) {
    if (!window.confirm(`Delete "${document.name}" and its indexed passages?`)) return;
    try {
      await deleteRagDocument(document.document_id);
      await refreshDocuments();
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <div className="space-y-3">
      <div className="space-y-2 rounded-lg border border-gray-200 p-3 dark:border-gray-700">
        <div className="flex items-center gap-2">
          <select
            value={scope}
            onChange={(event) => setScope(event.target.value)}
            aria-label="Scope for the next document"
            className="min-w-0 flex-1 rounded border border-gray-200 bg-white px-2 py-1 text-xs text-gray-700 dark:border-gray-700 dark:bg-gray-900 dark:text-gray-200"
          >
            <option value="global">All models</option>
            {models.map((model) => (
              <option key={model.model_id} value={model.model_id}>
                Only {model.name}
              </option>
            ))}
          </select>
          <button
            type="button"
            disabled={uploading}
            onClick={() => inputRef.current?.click()}
            className="shrink-0 rounded-md bg-blue-600 px-3 py-1 text-xs font-medium text-white transition-colors hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-blue-300"
          >
            {uploading ? "Preparing…" : "Add document"}
          </button>
          <input
            ref={inputRef}
            type="file"
            accept={DOCUMENT_ACCEPT}
            className="hidden"
            onChange={handleFile}
          />
        </div>
        <p className="text-[11px] leading-4 text-gray-400 dark:text-gray-500">
          PDF, Markdown or text. You see the estimate before anything is indexed.
        </p>
        {error && <p className="text-xs text-red-600 dark:text-red-400">{error}</p>}
      </div>

      {jobs.length > 0 && (
        <div className="space-y-2">
          {jobs.map((job) => (
            <JobRow key={job.jobId} job={job} />
          ))}
        </div>
      )}

      {documents.length === 0 ? (
        <p className="text-xs italic text-gray-400 dark:text-gray-500">No documents indexed yet.</p>
      ) : (
        <div className="space-y-2">
          {documents.map((document) => (
            <div
              key={document.document_id}
              className="flex items-start justify-between gap-2 rounded-lg border border-gray-200 bg-white p-3 text-xs dark:border-gray-700 dark:bg-gray-900"
            >
              <div className="min-w-0 flex-1">
                <p className="truncate font-semibold text-gray-800 dark:text-gray-100">{document.name}</p>
                <p className="text-gray-500 dark:text-gray-400">
                  {scopeLabel(document.scope)} · {document.chunks} chunks
                </p>
              </div>
              <button
                type="button"
                onClick={() => handleDelete(document)}
                title="Delete document"
                className="shrink-0 rounded border border-gray-200 px-1.5 py-0.5 text-gray-400 transition-colors hover:border-red-300 hover:text-red-500 dark:border-gray-700 dark:text-gray-500"
              >
                ✕
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
