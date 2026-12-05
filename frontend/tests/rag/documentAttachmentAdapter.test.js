import test from "node:test";
import assert from "node:assert/strict";
import { createDocumentAttachmentAdapter } from "../../src/components/Rag/documentAttachmentAdapter.js";
import { getRagJobsSnapshot } from "../../src/components/Rag/ragJobs.js";

/** Replaces fetch with a table of "METHOD /path" routes; records every call in order. */
function mockRagApi(routes) {
  const calls = [];
  globalThis.fetch = async (url, init = {}) => {
    const method = init.method ?? "GET";
    calls.push(`${method} ${url}`);
    const route = routes[`${method} ${url}`];
    if (!route) throw new Error(`unexpected request ${method} ${url}`);
    const { status = 200, body = null } = route;
    return new Response(body === null ? null : JSON.stringify(body), {
      status,
      headers: { "content-type": "application/json" },
    });
  };
  return calls;
}

function job(jobId, status, extra = {}) {
  return {
    job_id: jobId,
    name: "spike.md",
    kind: "md",
    scope: "global",
    size_bytes: 10,
    status,
    progress: { stage: null, pages_done: null, pages_total: null, chunks_done: 0, chunks_total: 0 },
    document_id: null,
    chunks: null,
    error: null,
    ...extra,
  };
}

function uploadRoutes(jobId) {
  return {
    "POST /api/rag/uploads": { status: 202, body: job(jobId, "awaiting_confirmation") },
    [`POST /api/rag/uploads/${jobId}/estimate`]: {
      body: { kind: "md", pages: null, vlm_calls: 0, chunks: 2 },
    },
  };
}

const markdown = () => new File(["# Title\n\nSecret body text."], "spike.md", { type: "" });

test("add uploads without confirming and returns a pending document attachment", async () => {
  const calls = mockRagApi({
    ...uploadRoutes("job-add"),
  });
  const adapter = createDocumentAttachmentAdapter();

  const attachment = await adapter.add({ file: markdown() });

  assert.deepEqual(calls, [
    "POST /api/rag/uploads",
    "POST /api/rag/uploads/job-add/estimate",
  ]);
  assert.equal(attachment.type, "document");
  assert.equal(attachment.name, "spike.md");
  assert.equal(attachment.status.type, "requires-action");
  assert.equal(attachment.status.reason, "composer-send");
  assert.ok(attachment.id);
  const record = getRagJobsSnapshot().jobs.find((entry) => entry.jobId === "job-add");
  assert.equal(record.attachmentId, attachment.id);
  assert.deepEqual(record.estimate, { kind: "md", pages: null, vlm_calls: 0, chunks: 2 });
});

test("send confirms the job and returns a complete attachment with no model content", async () => {
  const calls = mockRagApi({
    ...uploadRoutes("job-send"),
    "POST /api/rag/uploads/job-send/confirm": { status: 202, body: job("job-send", "queued") },
    "GET /api/rag/jobs/job-send": { body: job("job-send", "done", { document_id: "d1", chunks: 2 }) },
  });
  const adapter = createDocumentAttachmentAdapter();
  const attachment = await adapter.add({ file: markdown() });

  const sent = await adapter.send(attachment);

  assert.ok(calls.includes("POST /api/rag/uploads/job-send/confirm"));
  assert.equal(sent.status.type, "complete");
  // The converter flattens `content` into the message the agent receives, so it must stay empty.
  assert.deepEqual(sent.content, []);
  assert.ok(!JSON.stringify(sent).includes("Secret body text"));
});

test("remove cancels an unsent job, and does nothing after the attachment was sent", async () => {
  const calls = mockRagApi({
    ...uploadRoutes("job-remove"),
    "POST /api/rag/jobs/job-remove/cancel": { body: job("job-remove", "cancelled") },
  });
  const adapter = createDocumentAttachmentAdapter();
  const attachment = await adapter.add({ file: markdown() });

  await adapter.remove(attachment);
  assert.ok(calls.includes("POST /api/rag/jobs/job-remove/cancel"));

  const sentCalls = mockRagApi({
    ...uploadRoutes("job-sent-remove"),
    "POST /api/rag/uploads/job-sent-remove/confirm": { status: 202, body: job("job-sent-remove", "queued") },
    "GET /api/rag/jobs/job-sent-remove": { body: job("job-sent-remove", "done") },
  });
  const second = await adapter.add({ file: markdown() });
  await adapter.send(second);
  await adapter.remove(second);
  assert.ok(!sentCalls.includes("POST /api/rag/uploads/job-sent-remove/cancel"));
});

test("add rejects a file type the document adapter does not accept, without any request", async () => {
  const calls = mockRagApi({});
  const adapter = createDocumentAttachmentAdapter();

  await assert.rejects(
    adapter.add({ file: new File(["x"], "model.pkl", { type: "" }) }),
    /PDF, Markdown or text/,
  );
  assert.equal(calls.length, 0);
});

test("add cancels the job and throws when the estimate fails", async () => {
  const calls = mockRagApi({
    "POST /api/rag/uploads": { status: 202, body: job("job-501", "awaiting_confirmation") },
    "POST /api/rag/uploads/job-501/estimate": { status: 501, body: { detail: "No PDF parser." } },
    "POST /api/rag/jobs/job-501/cancel": { body: job("job-501", "cancelled") },
  });
  const adapter = createDocumentAttachmentAdapter();

  await assert.rejects(adapter.add({ file: markdown() }), /No PDF parser\./);
  assert.ok(calls.includes("POST /api/rag/jobs/job-501/cancel"));
});
