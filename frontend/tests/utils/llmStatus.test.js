import assert from "node:assert/strict";
import test from "node:test";

import { getLlmStatus } from "../../src/services/api.js";

function stubFetch(response) {
  const original = globalThis.fetch;
  globalThis.fetch = async () => {
    if (response instanceof Error) throw response;
    return response;
  };
  return () => {
    globalThis.fetch = original;
  };
}

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

test("getLlmStatus returns the controller status", async () => {
  const restore = stubFetch(jsonResponse({ state: "loading", active: null }));
  try {
    assert.deepEqual(await getLlmStatus(), { state: "loading", active: null });
  } finally {
    restore();
  }
});

test("getLlmStatus returns null when the deployment has no controller", async () => {
  const spaFallback = new Response("<html></html>", {
    status: 200,
    headers: { "Content-Type": "text/html" },
  });
  let restore = stubFetch(spaFallback);
  try {
    assert.equal(await getLlmStatus(), null);
  } finally {
    restore();
  }

  restore = stubFetch(new Response("not found", { status: 404 }));
  try {
    assert.equal(await getLlmStatus(), null);
  } finally {
    restore();
  }
});

test("getLlmStatus throws on a failed poll so the caller keeps its last status", async () => {
  let restore = stubFetch(new Response("bad gateway", { status: 502 }));
  try {
    await assert.rejects(() => getLlmStatus(), /502/);
  } finally {
    restore();
  }

  restore = stubFetch(new TypeError("network down"));
  try {
    await assert.rejects(() => getLlmStatus(), /network down/);
  } finally {
    restore();
  }
});
