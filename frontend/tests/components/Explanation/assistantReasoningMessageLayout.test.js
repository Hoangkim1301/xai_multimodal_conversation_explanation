import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

const source = readFileSync(
  fileURLToPath(new URL("../../../src/components/Chat/AssistantReasoningMessage.jsx", import.meta.url)),
  "utf8",
);

test("keeps tool cards without rendering raw tool result JSON", () => {
  // Registered tool UI first, then the configured ToolFallback for unknown tools.
  assert.match(source, /\{part\.toolUI \?\?/);
  assert.match(source, /<ToolFallbackComponent \{\.\.\.part\} \/>/);
  assert.doesNotMatch(source, /const toolResult =/);
  assert.doesNotMatch(source, /\{toolResult\}/);
  assert.doesNotMatch(source, /JSON\.stringify\(part\.args/);
});
