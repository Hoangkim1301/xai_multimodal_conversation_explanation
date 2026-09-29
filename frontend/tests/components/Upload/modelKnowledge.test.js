import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { afterEach, test } from "node:test";

import {
  deleteModelKnowledge,
  listModelKnowledge,
  uploadModelKnowledge,
} from "../../../src/services/api.js";

const managerSource = readFileSync(
  fileURLToPath(
    new URL("../../../src/components/Upload/ModelKnowledgeManager.jsx", import.meta.url),
  ),
  "utf8",
);
const modelListSource = readFileSync(
  fileURLToPath(
    new URL("../../../src/components/Upload/ModelList.jsx", import.meta.url),
  ),
  "utf8",
);
const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

test("model knowledge API lists, uploads, and deletes within the model scope", async () => {
  const calls = [];
  globalThis.fetch = async (url, options = {}) => {
    calls.push({ url, options });
    return { ok: true, json: async () => ({ documents: ["guide.md"] }) };
  };

  await listModelKnowledge("model-1");
  await uploadModelKnowledge("model-1", new File(["notes"], "guide.md"));
  await deleteModelKnowledge("model-1", "guide.md");

  assert.deepEqual(calls.map(({ url }) => url), [
    "/api/models/model-1/knowledge",
    "/api/models/model-1/knowledge",
    "/api/models/model-1/knowledge/guide.md",
  ]);
  assert.equal(calls[1].options.method, "POST");
  assert.ok(calls[1].options.body instanceof FormData);
  assert.equal(calls[2].options.method, "DELETE");
});

test("model knowledge API surfaces server errors and the manager exposes them accessibly", async () => {
  globalThis.fetch = async () => ({
    ok: false,
    status: 409,
    json: async () => ({ detail: "A document with this name already exists" }),
  });

  await assert.rejects(
    uploadModelKnowledge("model-1", new File(["notes"], "guide.md")),
    /already exists/,
  );
  assert.match(managerSource, /role="alert"/);
});

test("model deletion failures are surfaced in an accessible alert", () => {
  assert.match(modelListSource, /setDeleteError\(err\.message/);
  assert.match(modelListSource, /role="alert"/);
});
