import { useState } from "react";
import { cancelRagIndexing, confirmRagIndexing } from "./ragJobs.js";
import { useRagJobs } from "./useRagJobs.js";
import { describeRagJob } from "./ragJobText.js";

function DocumentIcon() {
  return (
    <svg viewBox="0 0 16 16" fill="none" aria-hidden="true" className="h-4 w-4">
      <path
        d="M4.5 2.5h4.8L12 5.2v8.3H4.5z M9.2 2.5v2.8H12"
        stroke="currentColor"
        strokeWidth="1.2"
        strokeLinejoin="round"
      />
    </svg>
  );
}

const ACTION_CLASS =
  "rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] font-medium text-slate-600 transition-colors hover:border-blue-300 hover:text-blue-600 disabled:cursor-not-allowed disabled:opacity-45 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-200 dark:hover:border-blue-500 dark:hover:text-blue-400";

/**
 * Composer chip for a document attachment. The estimate comes from `add`; "Index" confirms the job
 * (or `send` does, if the user only sends the message). Progress and Cancel follow the job.
 */
export default function DocumentDraftChip({ attachment, onRemove }) {
  const { jobs } = useRagJobs();
  const record = jobs.find((job) => job.attachmentId === attachment.id);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  async function run(action) {
    setBusy(true);
    setError(null);
    try {
      await action();
    } catch (err) {
      setError(err.message || "The document action failed.");
    } finally {
      setBusy(false);
    }
  }

  const status = record?.status;
  const canIndex = status === "awaiting_confirmation";
  const canCancel = status === "queued" || status === "running";
  const text = error ?? describeRagJob(record);

  return (
    <div className="mx-2 mt-2 flex items-center gap-2 rounded-md border border-slate-200 bg-slate-50 px-2 py-1.5 dark:border-slate-700 dark:bg-slate-900">
      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-sm bg-blue-50 text-blue-600 dark:bg-blue-950/40 dark:text-blue-400">
        <DocumentIcon />
      </div>
      <div className="min-w-0 flex-1">
        <p className="truncate text-[11px] font-medium text-slate-700 dark:text-slate-200">
          {attachment.name}
        </p>
        <p
          className={`truncate text-[10px] ${error || status === "failed" ? "text-red-600 dark:text-red-400" : "text-slate-400 dark:text-slate-500"}`}
        >
          {text}
        </p>
      </div>
      {canIndex && (
        <button
          type="button"
          disabled={busy}
          onClick={() => run(() => confirmRagIndexing(record.jobId))}
          className={ACTION_CLASS}
        >
          Index
        </button>
      )}
      {canCancel && (
        <button
          type="button"
          disabled={busy}
          onClick={() => run(() => cancelRagIndexing(record.jobId))}
          className={ACTION_CLASS}
        >
          Cancel
        </button>
      )}
      <button
        type="button"
        disabled={busy}
        onClick={() => run(onRemove)}
        className="rounded-sm p-1 text-slate-400 transition-colors hover:bg-red-50 hover:text-red-600 disabled:opacity-45 dark:text-slate-500 dark:hover:bg-red-950/40 dark:hover:text-red-400"
        title="Remove document"
        aria-label="Remove document"
      >
        <svg viewBox="0 0 16 16" fill="none" aria-hidden="true" className="h-3.5 w-3.5">
          <path d="m4 4 8 8M12 4l-8 8" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
      </button>
    </div>
  );
}
