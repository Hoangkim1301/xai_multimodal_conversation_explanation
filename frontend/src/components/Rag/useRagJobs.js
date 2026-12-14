import { useSyncExternalStore } from "react";
import { getRagJobsSnapshot, subscribeRagJobs } from "./ragJobs.js";

/** The ingestion job list and a counter that changes when a document finishes indexing. */
export function useRagJobs() {
  return useSyncExternalStore(subscribeRagJobs, getRagJobsSnapshot, getRagJobsSnapshot);
}
