import assert from "node:assert/strict";
import test from "node:test";

import { filterModels, setModelsOn } from "../../src/utils/modelList.js";

const MODELS = [
  { model_id: "a", name: "Diabetes", modality: "tabular", dataset_name: "pima" },
  { model_id: "b", name: "Reviews", modality: "text", dataset_name: "imdb" },
  { model_id: "c", name: "Digits", modality: "image" },
];
const ids = (models) => models.map((model) => model.model_id);
const ALL = ["a", "b", "c"];

test("the list is filtered by name or dataset, and by modality", () => {
  assert.deepEqual(ids(filterModels(MODELS, "", "all")), ALL);
  assert.deepEqual(ids(filterModels(MODELS, " DI ", "all")), ["a", "c"]);
  assert.deepEqual(ids(filterModels(MODELS, "imdb", "all")), ["b"]);
  assert.deepEqual(ids(filterModels(MODELS, "di", "image")), ["c"]);
});

test("switching several models off and on again", () => {
  assert.deepEqual(setModelsOn(null, ALL, ["a", "c"], false), ["b"]);
  assert.deepEqual(setModelsOn(["b"], ALL, ["a"], true), ["b", "a"]);
  assert.equal(setModelsOn(["b"], ALL, ["a", "c"], true), null);
  assert.deepEqual(setModelsOn(null, ALL, ALL, false), []);
});

test("after models are deleted, a scope that covers the rest is 'all' again", () => {
  assert.equal(setModelsOn(["a", "c"], ["a", "c"], [], true), null);
  assert.deepEqual(setModelsOn([], ["a"], [], true), []);
});
