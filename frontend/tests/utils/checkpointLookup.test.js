import test from "node:test";
import assert from "node:assert/strict";
import { findForkCheckpointId } from "../../src/utils/checkpointLookup.js";

/** One history entry: the messages stored at a checkpoint. */
function state(checkpointId, messages) {
  return { values: { messages }, checkpoint: { checkpoint_id: checkpointId } };
}

const u1 = { id: "u1", type: "human" };
const a1 = { id: "a1", type: "ai" };
const u2 = { id: "u2", type: "human" };
const a2 = { id: "a2", type: "ai" };

// Newest first, as getHistory returns it.
const history = [
  state("cp-4", [u1, a1, u2, a2]),
  state("cp-3", [u1, a1, u2]),
  state("cp-2", [u1, a1]),
  state("cp-1", [u1]),
  state("cp-0", []),
];

test("returns the checkpoint whose messages equal the kept prefix", () => {
  assert.equal(findForkCheckpointId(history, [u1, a1]), "cp-2");
  assert.equal(findForkCheckpointId(history, [u1]), "cp-1");
});

test("returns the newest matching checkpoint when several states hold the same messages", () => {
  const duplicated = [state("cp-new", [u1]), state("cp-old", [u1])];
  assert.equal(findForkCheckpointId(duplicated, [u1]), "cp-new");
});

test("an empty prefix matches the empty initial state (editing the first turn)", () => {
  assert.equal(findForkCheckpointId(history, []), "cp-0");
});

test("returns null when no state matches the prefix", () => {
  assert.equal(findForkCheckpointId(history, [a1]), null);
  assert.equal(findForkCheckpointId(history, [u1, u2]), null);
});

test("never matches messages without string ids", () => {
  const noIds = [state("cp-x", [{ type: "human" }])];
  assert.equal(findForkCheckpointId(noIds, [{ type: "human" }]), null);
});

test("a matching state without a checkpoint id yields null", () => {
  assert.equal(findForkCheckpointId([{ values: { messages: [u1] } }], [u1]), null);
});

test("tolerates missing history and states without messages", () => {
  assert.equal(findForkCheckpointId(undefined, [u1]), null);
  assert.equal(findForkCheckpointId([{ values: {} }, { checkpoint: null }], [u1]), null);
});
