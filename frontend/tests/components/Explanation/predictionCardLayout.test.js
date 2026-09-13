import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

const cardSource = readFileSync(
  fileURLToPath(new URL("../../../src/components/Explanation/PredictionCard.jsx", import.meta.url)),
  "utf8",
);

test("renders input features before label, confidence, and probabilities", () => {
  const featureIndex = cardSource.indexOf("{inputFeatures.length > 0 && (");
  const labelIndex = cardSource.indexOf("Predicted label");
  const confidenceIndex = cardSource.indexOf("Confidence:");
  const probabilitiesIndex = cardSource.indexOf("{data.all_probabilities && (");

  assert.ok(featureIndex >= 0, "static input feature block should exist");
  assert.ok(featureIndex < labelIndex, "input features should precede the label");
  assert.ok(labelIndex < confidenceIndex, "label should precede confidence");
  assert.ok(confidenceIndex < probabilitiesIndex, "confidence should precede probabilities");
  assert.equal(cardSource.includes("<details"), false);
});

test("uses shared result normalization and prediction-safe preprocessing wording", () => {
  assert.match(cardSource, /import \{ normalizeToolResult \} from "\.\.\/\.\.\/utils\/normalizeToolResult"/);
  assert.match(cardSource, /<PreprocessingNotice result=\{data\} \/>/);
  assert.doesNotMatch(cardSource, /visualization=\{true\}/);
  assert.match(cardSource, /data\.raw/);
});
