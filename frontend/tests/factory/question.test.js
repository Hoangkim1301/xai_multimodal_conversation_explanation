import { test } from "node:test";
import assert from "node:assert/strict";
import { whyQuestion } from "../../src/components/Factory/question.js";

test("the question names the machine and carries its input row unchanged", () => {
  const instance = { model: "model3", age_years: 14, volt_mean_3h: 170.123 };
  const text = whyQuestion({
    machine_id: 3,
    prediction: "failure",
    feature_time: "2015-12-03 21:00:00",
    instance,
  });
  assert.match(text, /predict "failure" for machine 3 /);
  assert.deepEqual(JSON.parse(text.split("\n").at(-1)), instance);
});
