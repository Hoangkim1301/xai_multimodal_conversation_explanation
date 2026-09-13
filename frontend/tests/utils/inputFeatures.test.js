import test from "node:test";
import assert from "node:assert/strict";
import { getDisplayableInputFeatures } from "../../src/utils/inputFeatures.js";

test("returns tabular feature entries and excludes instance_id", () => {
  assert.deepEqual(
    getDisplayableInputFeatures({ age: 48, blood_pressure: 130, instance_id: "img-1" }),
    [["age", 48], ["blood_pressure", 130]],
  );
});

test("returns no entries for missing or non-object instances", () => {
  assert.deepEqual(getDisplayableInputFeatures(undefined), []);
  assert.deepEqual(getDisplayableInputFeatures("free text"), []);
  assert.deepEqual(getDisplayableInputFeatures([]), []);
});
