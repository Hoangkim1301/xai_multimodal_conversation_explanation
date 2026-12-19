import test from "node:test";
import assert from "node:assert/strict";
import {
  latestUsage,
  messageTokens,
  usageFromChunk,
  usageFromMessages,
} from "../../src/utils/messageUsage.js";

const ai = (id, usage, split) => ({
  id,
  type: "ai",
  usage_metadata: usage,
  additional_kwargs: split ? { context_split: split } : {},
});

test("messageTokens uses total_tokens, else input plus output, else null", () => {
  assert.equal(messageTokens(ai("a", { input_tokens: 90, output_tokens: 10, total_tokens: 100 })), 100);
  assert.equal(messageTokens(ai("a", { input_tokens: 90, output_tokens: 10 })), 100);
  assert.equal(messageTokens(ai("a", undefined)), null);
  assert.equal(messageTokens(ai("a", { total_tokens: 0 })), null);
  assert.equal(messageTokens(null), null);
});

test("usageFromMessages reads the tokens and the backend split, and skips the rest", () => {
  const pairs = usageFromMessages([
    ai("a1", { total_tokens: 10 }),
    { type: "human", id: "h1" },
    ai(undefined, { total_tokens: 5 }),
    ai("a2", { total_tokens: 30 }, { system: 8, tools: 12 }),
  ]);
  assert.deepEqual(pairs, [
    ["a1", { tokens: 10 }],
    ["a2", { tokens: 30, system: 8, tools: 12 }],
  ]);
  assert.deepEqual(usageFromMessages(undefined), []);
});

test("usageFromChunk reads a messages tuple and an updates object", () => {
  const tuple = { event: "messages|agent:1", data: [ai("a1", { total_tokens: 42 }), { langgraph_node: "model" }] };
  assert.deepEqual(usageFromChunk(tuple), [["a1", { tokens: 42 }]]);

  const updates = {
    event: "updates",
    data: { model: { messages: [ai("a2", { total_tokens: 77 }, { system: 5, tools: 7 })] }, tools: null },
  };
  assert.deepEqual(usageFromChunk(updates), [["a2", { tokens: 77, system: 5, tools: 7 }]]);

  assert.deepEqual(usageFromChunk({ event: "custom", data: {} }), []);
  assert.deepEqual(usageFromChunk({ event: "messages", data: [ai("a3", undefined), {}] }), []);
  assert.deepEqual(usageFromChunk(undefined), []);
});

test("latestUsage takes the newest message with a count and gives messages the rest", () => {
  const known = new Map([
    ["a1", { tokens: 10 }],
    ["a2", { tokens: 100, system: 30, tools: 20 }],
  ]);
  assert.deepEqual(latestUsage(["a1", "a2", "a3"], known), { tokens: 100, system: 30, tools: 20, messages: 50 });
  assert.deepEqual(latestUsage(["a1"], known), { tokens: 10, system: 0, tools: 0, messages: 10 });
  assert.deepEqual(latestUsage([], known), { tokens: 0, system: 0, tools: 0, messages: 0 });
});

test("latestUsage never lets the estimates exceed the reported total", () => {
  const known = new Map([["a1", { tokens: 50, system: 40, tools: 40 }]]);
  assert.deepEqual(latestUsage(["a1"], known), { tokens: 50, system: 40, tools: 10, messages: 0 });
});
