import assert from "node:assert/strict";
import test from "node:test";

import { getModelScope, scopeForThread, setModelScope } from "../../src/lib/modelScope.js";
import { describeScope, isModelOn, parseScope, toggleModel } from "../../src/utils/modelScope.js";
import { withThreadContext } from "../../src/utils/threadContextClient.js";

const ALL = ["a", "b", "c"];

test("null means every model is on, an array only the listed ones", () => {
  assert.equal(isModelOn(null, "a"), true);
  assert.equal(isModelOn(["b"], "a"), false);
  assert.equal(isModelOn(["b"], "b"), true);
  assert.equal(isModelOn([], "a"), false);
});

test("switching a model off from 'all' lists the others", () => {
  assert.deepEqual(toggleModel(null, ALL, "b"), ["a", "c"]);
});

test("switching the last missing model on goes back to 'all'", () => {
  assert.equal(toggleModel(["a", "c"], ALL, "b"), null);
});

test("switching on from 'none' selects just that model", () => {
  assert.deepEqual(toggleModel([], ALL, "c"), ["c"]);
});

test("describes the three states", () => {
  assert.equal(describeScope(null, ALL), "All models available");
  assert.equal(describeScope([], ALL), "All models off");
  assert.equal(describeScope(["a", "gone"], ALL), "1 of 3 models available");
});

test("a stored scope that is not a list of strings means all models", () => {
  assert.equal(parseScope(null), null);
  assert.equal(parseScope("not json"), null);
  assert.equal(parseScope('{"a":1}'), null);
  assert.equal(parseScope("[1]"), null);
  assert.deepEqual(parseScope('["a"]'), ["a"]);
  assert.deepEqual(parseScope("[]"), []);
});

test("the run context carries the scope only when the user limited the models", () => {
  const sent = [];
  const client = { runs: { stream: (_t, _a, payload) => sent.push(payload.context) } };
  const wrapped = withThreadContext(client);

  setModelScope(null);
  wrapped.runs.stream("t-all", "xai_agent", {});
  setModelScope([]);
  wrapped.runs.stream("t-none", "xai_agent", {});
  setModelScope(["a"]);
  wrapped.runs.stream("t-some", "xai_agent", {});
  setModelScope(null);

  assert.deepEqual(sent, [
    { thread_id: "t-all" },
    { thread_id: "t-none", available_model_ids: [] },
    { thread_id: "t-some", available_model_ids: ["a"] },
  ]);
});

test("a chat keeps the scope it started with when the draft changes later", () => {
  setModelScope(["a"]);
  assert.deepEqual(scopeForThread("t-fixed"), ["a"]);
  setModelScope(["b", "c"]);
  assert.deepEqual(scopeForThread("t-fixed"), ["a"]);
  assert.deepEqual(scopeForThread("t-new"), ["b", "c"]);
  setModelScope(null);
  assert.equal(scopeForThread("t-new-all"), null);
  assert.equal(getModelScope(), null);
});
