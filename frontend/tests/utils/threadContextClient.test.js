import assert from "node:assert/strict";
import test from "node:test";

import { unstable_createLangGraphStream } from "@assistant-ui/react-langgraph";

import { withThreadContext } from "../../src/utils/threadContextClient.js";

function fakeClient() {
  const calls = [];
  return {
    calls,
    client: {
      runs: {
        stream: (threadId, assistantId, payload) => {
          calls.push({ threadId, assistantId, payload });
          return "stream";
        },
      },
    },
  };
}

test("adds the thread id as run context and keeps the rest of the payload", () => {
  const { client, calls } = fakeClient();

  const result = withThreadContext(client).runs.stream("thread-1", "xai_agent", {
    input: { messages: [] },
    streamMode: ["messages"],
  });

  assert.equal(result, "stream");
  assert.deepEqual(calls, [
    {
      threadId: "thread-1",
      assistantId: "xai_agent",
      payload: {
        input: { messages: [] },
        streamMode: ["messages"],
        context: { thread_id: "thread-1" },
        metadata: { langfuse_session_id: "thread-1" },
      },
    },
  ]);
});

test("keeps existing run metadata and lets the Langfuse session key win over it", () => {
  const { client, calls } = fakeClient();

  withThreadContext(client).runs.stream("thread-2", "xai_agent", {
    input: {},
    metadata: { source: "chat", langfuse_session_id: "stale" },
  });

  assert.deepEqual(calls[0].payload.metadata, {
    source: "chat",
    langfuse_session_id: "thread-2",
  });
});

test("never sends config.configurable, which the server rejects together with context", () => {
  const { client, calls } = fakeClient();

  withThreadContext(client).runs.stream("thread-1", "xai_agent", {});

  assert.equal(calls[0].payload.config, undefined);
});

test("the assistant-ui stream helper reaches the SDK with the context of its own thread", async () => {
  const { client, calls } = fakeClient();
  const stream = unstable_createLangGraphStream({
    client: withThreadContext(client),
    assistantId: "xai_agent",
    streamSubgraphs: true,
  });

  await stream([{ type: "human", content: "Hi" }], {
    initialize: async () => ({ externalId: "thread-9", threadId: "thread-9" }),
  });

  assert.equal(calls.length, 1);
  assert.equal(calls[0].threadId, "thread-9");
  assert.equal(calls[0].assistantId, "xai_agent");
  assert.deepEqual(calls[0].payload.context, { thread_id: "thread-9" });
  assert.equal(calls[0].payload.streamSubgraphs, true);
  assert.equal(calls[0].payload.config, undefined);
});
