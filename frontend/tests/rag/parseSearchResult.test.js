import test from "node:test";
import assert from "node:assert/strict";
import { parseSearchResult } from "../../src/components/Rag/parseSearchResult.js";

const RESULT = [
  "Document search (mode: hybrid).",
  "",
  "[1] paper.pdf, section 4 Method > 4.2 DeepLIFT (chars 120-480)",
  "DeepLIFT compares activations to a reference.",
  "",
  "[2] notes.md (chars 0-90)",
  "The codeword is heron-maple-42.",
].join("\n");

test("parses mode, numbered passages, source, section and character span", () => {
  const parsed = parseSearchResult(RESULT);

  assert.equal(parsed.error, null);
  assert.equal(parsed.mode, "hybrid");
  assert.equal(parsed.note, null);
  assert.deepEqual(parsed.passages, [
    {
      number: 1,
      source: "paper.pdf",
      section: "4 Method > 4.2 DeepLIFT",
      start: 120,
      end: 480,
      text: "DeepLIFT compares activations to a reference.",
    },
    {
      number: 2,
      source: "notes.md",
      section: "",
      start: 0,
      end: 90,
      text: "The codeword is heron-maple-42.",
    },
  ]);
});

test("keeps the budget note out of the last passage and reports it", () => {
  const text = `${RESULT}\n\n(3 more passages omitted: result budget reached.)`;
  const parsed = parseSearchResult(text);

  assert.equal(parsed.passages.length, 2);
  assert.equal(parsed.passages[1].text, "The codeword is heron-maple-42.");
  assert.equal(parsed.note, "3 more passages omitted: result budget reached.");
});

test("reports an empty search without passages", () => {
  const parsed = parseSearchResult("Document search (mode: bm25). No passages matched the query.");

  assert.equal(parsed.passages.length, 0);
  assert.equal(parsed.error, null);
  assert.equal(parsed.mode, "bm25");
});

test("turns tool error strings into an error, never passages", () => {
  const parsed = parseSearchResult("ERROR: document search timed out after 10 seconds.");

  assert.equal(parsed.passages.length, 0);
  assert.equal(parsed.error, "document search timed out after 10 seconds.");
});

test("tolerates a non-string result without throwing", () => {
  const parsed = parseSearchResult(undefined);

  assert.equal(parsed.passages.length, 0);
  assert.equal(parsed.error, null);
});
