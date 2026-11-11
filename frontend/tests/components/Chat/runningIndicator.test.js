import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

const read = (path) => readFileSync(fileURLToPath(new URL(path, import.meta.url)), "utf8");

const messageSource = read("../../../src/components/Chat/AssistantReasoningMessage.jsx");
const indicatorSource = read("../../../src/components/Chat/RunningIndicator.jsx");
const appSource = read("../../../src/App.jsx");

test("the message renders the built-in indicator part instead of dropping it", () => {
  // GroupedParts emits { type: "indicator" } while running; a text-only filter would hide it.
  assert.match(messageSource, /part\.type === "indicator"/);
  assert.match(messageSource, /<RunningIndicator \/>/);
});

test("the thread footer covers the gap before the first assistant message", () => {
  assert.match(appSource, /MessagesFooter: PendingRunIndicator/);
  assert.match(indicatorSource, /s\.thread\.isRunning/);
  assert.match(indicatorSource, /role === "user"/);
});

test("the indicator respects reduced motion", () => {
  assert.match(indicatorSource, /motion-safe:animate-bounce/);
});
