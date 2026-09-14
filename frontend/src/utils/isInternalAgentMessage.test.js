import assert from "node:assert/strict";
import test from "node:test";

import { isInternalAgentMessage } from "./isInternalAgentMessage.js";

test("filters nested LLM stream events tagged nostream", () => {
  assert.equal(
    isInternalAgentMessage({
      event: "messages/complete",
      data: [{ type: "ai", content: "{\"opinion_label\":\"high\"}" }, { tags: ["nostream"] }],
    }),
    true,
  );
});

test("keeps visible agent messages", () => {
  assert.equal(
    isInternalAgentMessage({
      event: "messages/complete",
      data: [{ type: "ai", content: "Final response" }, { langgraph_node: "agent" }],
    }),
    false,
  );
});
