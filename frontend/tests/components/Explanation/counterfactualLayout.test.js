import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

const source = readFileSync(
  fileURLToPath(new URL("../../../src/components/Explanation/CounterfactualTable.jsx", import.meta.url)),
  "utf8",
);

test("renders input features after the current and target labels", () => {
  const labelsIndex = source.indexOf(">Target:</span>");
  const featureIndex = source.indexOf("<dl className=\"mt-2 grid");

  assert.match(source, /getDisplayableInputFeatures\(args\?\.instance\)/);
  assert.ok(labelsIndex >= 0, "current and target labels should exist");
  assert.ok(featureIndex > labelsIndex, "input features should follow the labels");
});
