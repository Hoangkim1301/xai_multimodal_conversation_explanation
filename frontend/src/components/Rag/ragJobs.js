/**
 * Browser-side state of document ingestion jobs, shared by the composer chip, the library panel
 * and the attachment adapter. The server keeps the job (in memory, see backend `src/rag/jobs.py`);
 * this store mirrors it, polls while a job runs, and is the only place that calls the job routes.
 *
 * Lifecycle: upload (awaiting_confirmation, with estimate) -> confirm (queued, running) -> done
 * | failed | cancelled. A page reload drops this store, not the server-side jobs.
 */
import {
  cancelRagJob,
  confirmRagUpload,
  estimateRagUpload,
  getRagJob,
  uploadRagDocument,
} from "../../services/api.js";

export const RAG_FINISHED_STATUSES = new Set(["done", "failed", "cancelled"]);
const POLL_INTERVAL_MS = 1000;

const records = new Map();
const pollers = new Map();
const listeners = new Set();
let snapshot = { jobs: [], docsVersion: 0 };

function publish({ docsChanged = false } = {}) {
  snapshot = {
    jobs: [...records.values()],
    docsVersion: docsChanged ? snapshot.docsVersion + 1 : snapshot.docsVersion,
  };
  listeners.forEach((listener) => listener());
}

function put(jobId, next, options) {
  records.set(jobId, next);
  publish(options);
  return next;
}

function fromServer(job, previous = {}) {
  return {
    ...previous,
    jobId: job.job_id,
    name: job.name,
    scope: job.scope,
    status: job.status,
    progress: job.progress,
    documentId: job.document_id,
    chunks: job.chunks,
    error: job.error,
  };
}

function stopPolling(jobId) {
  const timer = pollers.get(jobId);
  if (timer) clearInterval(timer);
  pollers.delete(jobId);
}

function startPolling(jobId) {
  if (pollers.has(jobId)) return;
  const timer = setInterval(async () => {
    try {
      const job = await getRagJob(jobId);
      const finished = RAG_FINISHED_STATUSES.has(job.status);
      if (finished) stopPolling(jobId);
      put(jobId, fromServer(job, records.get(jobId)), { docsChanged: job.status === "done" });
    } catch (error) {
      stopPolling(jobId);
      put(jobId, { ...records.get(jobId), error: error.message });
    }
  }, POLL_INTERVAL_MS);
  // Do not keep a finished test or a closed page alive.
  timer.unref?.();
  pollers.set(jobId, timer);
}

export function subscribeRagJobs(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function getRagJobsSnapshot() {
  return snapshot;
}

/**
 * Uploads a file without confirming it and fetches its estimate. Resolves with the job record.
 * On a failed estimate the server job is cancelled and the error is rethrown.
 */
export async function startRagUpload(file, scope, { attachmentId = null } = {}) {
  const job = await uploadRagDocument(file, scope);
  put(job.job_id, fromServer(job, { attachmentId, sent: false, estimate: null }));
  try {
    const estimate = await estimateRagUpload(job.job_id);
    return put(job.job_id, { ...records.get(job.job_id), estimate });
  } catch (error) {
    await cancelRagJob(job.job_id).catch(() => {});
    records.delete(job.job_id);
    publish();
    throw error;
  }
}

/** Starts ingestion of an awaiting job. Progress is polled until the job finishes. */
export async function confirmRagIndexing(jobId) {
  const job = await confirmRagUpload(jobId);
  put(jobId, fromServer(job, records.get(jobId)));
  startPolling(jobId);
}

/** Stops a job. Running jobs stop at the next stage boundary, with nothing written. */
export async function cancelRagIndexing(jobId) {
  const job = await cancelRagJob(jobId);
  put(jobId, fromServer(job, records.get(jobId)));
  if (RAG_FINISHED_STATUSES.has(job.status)) stopPolling(jobId);
  else startPolling(jobId);
}

/** Removes a finished job from this list (the server keeps its own short history). */
export function dismissRagJob(jobId) {
  stopPolling(jobId);
  records.delete(jobId);
  publish();
}

export function findRagJobByAttachment(attachmentId) {
  for (const record of records.values()) {
    if (record.attachmentId === attachmentId) return record;
  }
  return null;
}

/** Marks an attachment as sent with its message, so a later remove no longer cancels the job. */
export function markRagAttachmentSent(attachmentId) {
  const record = findRagJobByAttachment(attachmentId);
  if (record) put(record.jobId, { ...record, sent: true });
}
