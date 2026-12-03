import assert from "node:assert/strict";
import test from "node:test";

import {
  createImageAttachmentAdapter,
  resolvePendingImageUploads,
} from "../../src/utils/imageAttachmentAdapter.js";

test("createImageAttachmentAdapter stages, removes, and sends image attachments", async () => {
  const pendingFiles = new Map();
  const revoked = [];
  let seq = 0;

  const adapter = createImageAttachmentAdapter(pendingFiles, {
    createObjectUrl: (f) => `blob:mock-${++seq}-${f.name}`,
    revokeObjectUrl: (url) => revoked.push(url),
  });

  await assert.rejects(
    () => adapter.add({ file: { name: "notes.txt", type: "text/plain" } }),
    /Choose an image file/,
  );

  const file1 = { name: "first.png", type: "image/png" };
  const staged1 = await adapter.add({ file: file1 });
  assert.equal(staged1.type, "image");
  assert.equal(staged1.status.type, "requires-send");

  await adapter.remove(staged1);
  assert.deepEqual(revoked, ["blob:mock-1-first.png"]);

  const file2 = { name: "cat.jpg", type: "image/jpeg" };
  const staged2 = await adapter.add({ file: file2 });
  const sent = await adapter.send(staged2);
  assert.equal(sent.status.type, "complete");
  assert.deepEqual(sent.content, [{ type: "image", image: "blob:mock-2-cat.jpg" }]);
  assert.equal(pendingFiles.get("blob:mock-2-cat.jpg"), file2);
});

test("resolvePendingImageUploads uploads staged files and rewrites blob URLs", async () => {
  const file = { name: "dog.png", type: "image/png" };
  const pendingFiles = new Map([["blob:local-1", file]]);
  const uploadCalls = [];

  const originalMessages = [
    {
      type: "human",
      content: [
        { type: "text", text: "What breed is this?" },
        { type: "image_url", image_url: { url: "blob:local-1" } },
      ],
    },
  ];

  const resolved = await resolvePendingImageUploads(
    originalMessages,
    pendingFiles,
    async () => ({ externalId: "thread-123" }),
    async (f, tid, opts) => {
      uploadCalls.push({ file: f, threadId: tid, opts });
      return { instance_id: "inst-456" };
    },
    (tid, iid) => `/api/threads/${tid}/instances/${iid}/content`,
  );

  assert.equal(uploadCalls.length, 1);
  assert.deepEqual(uploadCalls[0], {
    file,
    threadId: "thread-123",
    opts: { preservePrevious: true },
  });
  assert.equal(
    resolved[0].content[1].image_url.url,
    "/api/threads/thread-123/instances/inst-456/content",
  );
  assert.equal(pendingFiles.size, 0);

  // Follow-up text turns with no pending files skip initialize() and return unchanged.
  let initCalled = false;
  const followUp = [{ type: "human", content: "Explain why" }];
  const same = await resolvePendingImageUploads(
    followUp,
    pendingFiles,
    async () => {
      initCalled = true;
      return { externalId: "thread-123" };
    },
    async () => {},
    () => "",
  );
  assert.equal(initCalled, false);
  assert.equal(same, followUp);
});
