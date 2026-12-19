import test from "node:test";
import assert from "node:assert/strict";
import {
  latestTokens,
  messageTokens,
  usageFromChunk,
  usageFromMessages,
} from "../../src/utils/messageUsage.js";

const ai = (id, usage) => ({ id, type: "ai", usage_metadata: usage });

test("messageTokens uses total_tokens, else input plus output, else null", () => {
  assert.equal(messageTokens(ai("a", { input_tokens: 90, output_tokens: 10, total_tokens: 100 })), 100);
  assert.equal(messageTokens(ai("a", { input_tokens: 90, output_tokens: 10 })), 100);
  assert.equal(messageTokens(ai("a", undefined)), null);
  assert.equal(messageTokens(ai("a", { total_tokens: 0 })), null);
  assert.equal(messageTokens(null), null);
});

test("usageFromMessages skips messages without an id or usage", () => {
  const pairs = usageFromMessages([
    ai("a1", { total_tokens: 10 }),
    { type: "human", id: "h1" },
    ai(undefined, { total_tokens: 5 }),
    ai("a2", { total_tokens: 30 }),
  ]);
  assert.deepEqual(pairs, [["a1", 10], ["a2", 30]]);
  assert.deepEqual(usageFromMessages(undefined), []);
});

test("usageFromChunk reads a messages tuple and an updates object", () => {
  const tuple = { event: "messages|agent:1", data: [ai("a1", { total_tokens: 42 }), { langgraph_node: "model" }] };
  assert.deepEqual(usageFromChunk(tuple), [["a1", 42]]);

  const updates = { event: "updates", data: { model: { messages: [ai("a2", { total_tokens: 77 })] }, tools: null } };
  assert.deepEqual(usageFromChunk(updates), [["a2", 77]]);

  assert.deepEqual(usageFromChunk({ event: "custom", data: {} }), []);
  assert.deepEqual(usageFromChunk({ event: "messages", data: [ai("a3", undefined), {}] }), []);
  assert.deepEqual(usageFromChunk(undefined), []);
});

test("latestTokens takes the newest message that has a count", () => {
  const known = new Map([["a1", 10], ["a2", 30]]);
  assert.equal(latestTokens(["a1", "a2", "a3"], known), 30);
  assert.equal(latestTokens(["a1"], known), 10);
  assert.equal(latestTokens([], known), 0);
  assert.equal(latestTokens(["x"], known), 0);
});
