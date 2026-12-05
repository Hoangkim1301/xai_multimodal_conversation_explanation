import test from "node:test";
import assert from "node:assert/strict";
import { isAcceptedFile } from "../../src/utils/fileAccept.js";

test("matches extensions regardless of the browser MIME type", () => {
  assert.equal(isAcceptedFile({ name: "paper.PDF", type: "" }, ".pdf,.md,.txt"), true);
  assert.equal(isAcceptedFile({ name: "notes.md", type: "" }, ".pdf,.md,.txt"), true);
  assert.equal(isAcceptedFile({ name: "model.pkl", type: "" }, ".pdf,.md,.txt"), false);
});

test("matches exact MIME types and type wildcards", () => {
  const accept = "image/png,image/*";
  assert.equal(isAcceptedFile({ name: "a.png", type: "image/png" }, accept), true);
  assert.equal(isAcceptedFile({ name: "a.webp", type: "image/webp" }, accept), true);
  assert.equal(isAcceptedFile({ name: "a.pdf", type: "application/pdf" }, accept), false);
});

test("ignores MIME parameters and rejects a missing file", () => {
  assert.equal(isAcceptedFile({ name: "a.txt", type: "text/plain; charset=utf-8" }, "text/plain"), true);
  assert.equal(isAcceptedFile(null, ".pdf"), false);
});
