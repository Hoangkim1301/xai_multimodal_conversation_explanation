import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

const cardSource = readFileSync(
  fileURLToPath(new URL("../../../src/components/Explanation/HowToStillCard.jsx", import.meta.url)),
  "utf8",
);

test("renders shared input features before the current prediction", () => {
  assert.match(cardSource, /getDisplayableInputFeatures\(args\?\.instance\)/);
  const featureIndex = cardSource.indexOf("{inputFeatures.length > 0 && (");
  const predictionIndex = cardSource.indexOf("Current prediction:");

  assert.ok(featureIndex >= 0, "static input feature block should exist");
  assert.ok(featureIndex < predictionIndex, "input features should precede current prediction");
});
