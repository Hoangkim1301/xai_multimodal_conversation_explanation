import test from "node:test";
import assert from "node:assert/strict";

import { normalizeToolResult } from "./normalizeToolResult.js";

test("normalizes a JSON-string tool result", () => {
  const result = normalizeToolResult(
    JSON.stringify({ counterfactuals: [{ predicted_label: "low" }] }),
  );

  assert.deepEqual(result, { counterfactuals: [{ predicted_label: "low" }] });
});

test("preserves an object tool result", () => {
  const result = { counterfactuals: [] };

  assert.equal(normalizeToolResult(result), result);
});

test("returns an error and raw text for an invalid JSON-string result", () => {
  assert.deepEqual(normalizeToolResult("not JSON"), {
    error: "Tool returned malformed data.",
    raw: "not JSON",
  });
});
