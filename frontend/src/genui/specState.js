// What a render_spec tool call shows, as a pure function (docs/adr/0009).
//
// The Python tool returns the full spec as the artifact. Before the result arrives (the tool
// call is still streaming) the spec is rebuilt from the growing `patches` argument, which
// renders progressively. A patch that continues an earlier spec of the same title cannot be
// drawn before the result (its root was set by the earlier call), so it waits for the artifact.
import { parseSpecStream } from "generative-frame/spec";

export function specForPart({ args, artifact, running }) {
  if (artifact && typeof artifact === "object" && artifact.spec?.root) {
    return { spec: artifact.spec, issues: artifact.issues ?? [], streaming: false };
  }
  if (args && typeof args.spec === "object" && args.spec?.root) {
    return { spec: args.spec, issues: [], streaming: Boolean(running) };
  }
  if (args && typeof args.patches === "string" && args.patches.trim()) {
    const { spec } = parseSpecStream(args.patches, { mode: "jsonl" });
    if (spec?.root) return { spec, issues: [], streaming: Boolean(running) };
  }
  return null;
}

// The part of an earlier tool call that a ToolResult element points at, searched in every message
// of the thread (the call is often in an earlier assistant message of the same turn).
export function findToolPart(messages, callId) {
  for (const message of messages ?? []) {
    for (const part of message.content ?? []) {
      if (part?.type === "tool-call" && part.toolCallId === callId) return part;
    }
  }
  return null;
}

// Whether a render_spec result is only an error string (no spec was built).
export function isSpecError(result) {
  return typeof result === "string" && result.startsWith("ERROR:");
}
