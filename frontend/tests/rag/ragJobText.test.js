import test from "node:test";
import assert from "node:assert/strict";
import { describeEstimate, describeRagJob } from "../../src/components/Rag/ragJobText.js";

test("describes a PDF estimate with its VLM calls and a text estimate with its chunks", () => {
  assert.equal(describeEstimate({ kind: "pdf", pages: 1, vlm_calls: 0 }), "1 page");
  assert.equal(describeEstimate({ kind: "pdf", pages: 3, vlm_calls: 3 }), "3 pages, 3 VLM calls");
  assert.equal(describeEstimate({ kind: "md", pages: null, chunks: 1 }), "1 chunk");
  assert.equal(describeEstimate(null), "Estimating…");
});

test("describes each job state, including the parse progress", () => {
  assert.equal(
    describeRagJob({ status: "awaiting_confirmation", estimate: { kind: "md", chunks: 2 } }),
    "2 chunks · not indexed yet",
  );
  assert.equal(
    describeRagJob({
      status: "running",
      progress: { stage: "parsing", pages_done: 1, pages_total: 2 },
    }),
    "Parsing page 1 of 2",
  );
  assert.equal(describeRagJob({ status: "done", chunks: 2 }), "Indexed · 2 chunks");
  assert.equal(describeRagJob({ status: "failed", error: "not a PDF" }), "Failed: not a PDF");
  assert.equal(describeRagJob({ status: "cancelled" }), "Cancelled");
  assert.equal(describeRagJob(undefined), "Preparing…");
});
