import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

const source = readFileSync(
  fileURLToPath(new URL("../../../src/components/Chat/AssistantReasoningMessage.jsx", import.meta.url)),
  "utf8",
);

test("shows one trace per turn with the registered tool cards under it", () => {
  // The first block of a turn holds the whole trace, then the cards, above the answer.
  assert.match(source, /<TurnTrace parts=\{parts\} lastId=\{lastId\} \/>/);
  assert.match(source, /<TurnCards parts=\{parts\} \/>/);
  // Cards come from the tool UI registry, and refused calls get no card.
  assert.match(source, /s\.tools\.toolUIs/);
  assert.match(source, /isRefused/);
  // Arguments and result are shown as JSON in the trace, with the model-used card inside it.
  assert.match(source, /<ToolTrace/);
  assert.match(source, /JSON\.stringify\(part\.args/);
  assert.doesNotMatch(source, /const toolResult =/);
  assert.doesNotMatch(source, /\{toolResult\}/);
});
