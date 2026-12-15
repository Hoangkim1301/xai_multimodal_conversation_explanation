import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

const source = readFileSync(
  fileURLToPath(new URL("../../../src/components/Explanation/LocalExplanation.jsx", import.meta.url)),
  "utf8",
);

test("uses the shared local-explanation card order for every modality", () => {
  assert.equal((source.match(/<InputFeatures instance=\{instance\} \/>/g) || []).length, 3);

  const titleIndex = source.indexOf("get local explanation");
  const featuresIndex = source.indexOf("<InputFeatures instance={instance} />");
  const labelIndex = source.indexOf("Predicted label");

  assert.ok(titleIndex < featuresIndex, "card title should precede input features");
  assert.ok(featuresIndex < labelIndex, "input features should precede predicted label");
});

test("provides dark surfaces for local explanation cards", () => {
  assert.match(source, /bg-surface/); // role token: white in light, gray-900 in dark (index.css)
  assert.match(source, /dark:bg-slate-900/);
  assert.match(source, /dark:text-slate-100/);
});
