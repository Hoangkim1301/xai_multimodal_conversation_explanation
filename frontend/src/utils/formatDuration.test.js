import assert from "node:assert/strict";
import test from "node:test";

import { formatDuration } from "./formatDuration.js";

test("formats sub-second durations in milliseconds", () => {
  assert.equal(formatDuration(0), "0 ms");
  assert.equal(formatDuration(850), "850 ms");
});

test("formats durations under a minute in seconds with one decimal", () => {
  assert.equal(formatDuration(1000), "1.0 s");
  assert.equal(formatDuration(4200), "4.2 s");
  assert.equal(formatDuration(59_949), "59.9 s");
});

test("formats durations of a minute or more as minutes and seconds", () => {
  assert.equal(formatDuration(60_000), "1m 00s");
  assert.equal(formatDuration(65_000), "1m 05s");
  assert.equal(formatDuration(125_400), "2m 05s");
});

test("returns null for invalid input", () => {
  assert.equal(formatDuration(undefined), null);
  assert.equal(formatDuration(NaN), null);
  assert.equal(formatDuration(-1), null);
});
