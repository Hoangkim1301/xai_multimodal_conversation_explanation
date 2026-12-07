/** Short status lines for an ingestion job record (see `ragJobs.js`). Pure, so it is unit-tested. */

function plural(count, word) {
  return `${count} ${word}${count === 1 ? "" : "s"}`;
}

export function describeEstimate(estimate) {
  if (!estimate) return "Estimating…";
  if (estimate.kind === "pdf") {
    const vlm = estimate.vlm_calls ? `, ${plural(estimate.vlm_calls, "VLM call")}` : "";
    return `${plural(estimate.pages ?? 0, "page")}${vlm}`;
  }
  return plural(estimate.chunks ?? 0, "chunk");
}

export function describeProgress(progress) {
  if (!progress) return "Indexing…";
  if (progress.stage === "parsing" && progress.pages_total) {
    return `Parsing page ${progress.pages_done ?? 0} of ${progress.pages_total}`;
  }
  if (progress.stage === "embedding" && progress.chunks_total) {
    return `Embedding ${progress.chunks_done ?? 0} of ${progress.chunks_total} chunks`;
  }
  if (progress.stage === "storing") return "Storing";
  if (progress.stage === "chunking") return "Chunking";
  return "Indexing…";
}

/** One line for a job record: what it is waiting for, or how it ended. */
export function describeRagJob(record) {
  if (!record) return "Preparing…";
  switch (record.status) {
    case "awaiting_confirmation":
      return `${describeEstimate(record.estimate)} · not indexed yet`;
    case "queued":
      return "Queued";
    case "running":
      return describeProgress(record.progress);
    case "done":
      return `Indexed · ${plural(record.chunks ?? 0, "chunk")}`;
    case "failed":
      return `Failed: ${record.error ?? "unknown error"}`;
    case "cancelled":
      return "Cancelled";
    default:
      return record.error ? `Error: ${record.error}` : "Preparing…";
  }
}
