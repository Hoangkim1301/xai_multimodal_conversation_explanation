import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

const source = readFileSync(
  fileURLToPath(new URL("../../../src/components/Upload/MetadataForm.jsx", import.meta.url)),
  "utf8",
);

test("validates normalization values as finite numbers", () => {
  assert.match(source, /mean\.some\(\(value\) => !Number\.isFinite\(value\)\)/);
  assert.match(source, /std\.some\(\(value\) => !Number\.isFinite\(value\)\)/);
  assert.doesNotMatch(source, /mean\.some\(Number\.isNaN\)/);
  assert.doesNotMatch(source, /std\.some\(Number\.isNaN\)/);
});

test("keeps .pt uploads in image mode", () => {
  assert.match(source, /const imageModel = imageFile \|\| Boolean\(imageMode\)/);
  assert.match(source, /disabled=\{imageFile\}/);
});

test("inspects selected models and exposes editable detected metadata", () => {
  assert.match(source, /inspectModel/);
  assert.match(source, /Detected/);
  assert.match(source, /Description/);
  assert.match(source, /Training notes/);
});
