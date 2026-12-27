import assert from "node:assert/strict";
import test from "node:test";

import { welcomeSuggestions } from "../../src/utils/welcome.js";

const texts = (models) => welcomeSuggestions(models).map((item) => item.prompt);

test("without models only the catalog question is offered", () => {
  assert.equal(welcomeSuggestions([]).length, 1);
});

test("sample models get their own questions", () => {
  const prompts = texts([{ name: "banking77" }, { name: "palmer-penguins" }]);
  assert.equal(prompts.length, 3);
  assert.match(prompts[1], /banking77/);
  assert.match(prompts[2], /palmer-penguins/);
});

test("other models are asked about by name", () => {
  assert.match(texts([{ name: "churn" }])[1], /churn/);
});
