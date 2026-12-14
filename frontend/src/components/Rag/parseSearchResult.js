/**
 * Reads the text returned by the backend's `search_documents` tool (see
 * `backend/src/rag/core/format.py`) into passages for the citation card.
 *
 * The tool returns a string, so this parser is the only place that knows its layout:
 *   "Document search (mode: <mode>). ..."
 *   "[n] <file>[, section <path>] (chars <start>-<end>)\n<text>"  (blocks separated by blank lines)
 *   "(<k> more passages omitted: result budget reached.)"
 *   "ERROR: <message>"  (the tool never raises; it returns an error string)
 */

const HEADER_RE = /^Document search \(mode: ([^)]*)\)\./;
const BLOCK_START_RE = /\n\n(?=\[\d+\] )/;
const BLOCK_HEAD_RE = /^\[(\d+)\] (.+?)(?:, section (.+?))? \(chars (\d+)-(\d+)\)\n?/;
const NOTE_RE = /\n\n(\(\d+ more passages? omitted[^\n]*\))\s*$/;

export function parseSearchResult(result) {
  const empty = { mode: null, passages: [], note: null, error: null };
  if (typeof result !== "string") return empty;

  const trimmed = result.trim();
  if (trimmed.startsWith("ERROR:")) {
    return { ...empty, error: trimmed.slice("ERROR:".length).trim() };
  }

  const header = HEADER_RE.exec(trimmed);
  const mode = header ? header[1] : null;

  let body = header ? trimmed.slice(header[0].length) : trimmed;
  let note = null;
  const noteMatch = NOTE_RE.exec(body);
  if (noteMatch) {
    note = noteMatch[1].replace(/^\(|\)$/g, "");
    body = body.slice(0, noteMatch.index);
  }

  const passages = body
    .split(BLOCK_START_RE)
    .map(parseBlock)
    .filter((passage) => passage !== null);

  return { mode, passages, note, error: null };
}

function parseBlock(block) {
  const head = BLOCK_HEAD_RE.exec(block);
  if (!head) return null;
  return {
    number: Number(head[1]),
    source: head[2],
    section: head[3] ?? "",
    start: Number(head[4]),
    end: Number(head[5]),
    text: block.slice(head[0].length).replace(/\s+$/, ""),
  };
}
