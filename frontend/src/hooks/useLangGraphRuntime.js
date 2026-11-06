import { useMemo } from "react";
import {
  unstable_createLangGraphStream,
  useLangGraphRuntime,
} from "@assistant-ui/react-langgraph";
import { createAssistantStream } from "assistant-stream";
import { client } from "../lib/langgraph";
import { setRunDuration } from "../lib/runDuration";
import { deleteThreadInstance } from "../services/api";
import { isInternalAgentMessage } from "../utils/isInternalAgentMessage";

/** LangGraph message ID of an assistant message in a `messages*` stream chunk, or null. */
function getAssistantMessageId(chunk) {
  if (typeof chunk?.event !== "string" || !chunk.event.startsWith("messages")) return null;
  const message = Array.isArray(chunk.data) ? chunk.data[0] : null;
  if (typeof message?.id !== "string") return null;
  return message.type === "ai" || message.type === "AIMessageChunk" ? message.id : null;
}

/**
 * Builds the stream callback using the official assistant-ui helper, wrapped
 * to drop custom events (the backend's step events are not shown; the trace
 * comes from the message parts) and to record how long each run took
 * (send -> stream end, including tool execution).
 */
function createStreamWithStepCapture() {
  const baseStream = unstable_createLangGraphStream({
    client,
    assistantId: "xai_agent",
    streamMode: ["messages", "updates", "custom"],
    // The agent runs as a subgraph node; without this its token messages are not streamed.
    streamSubgraphs: true,
  });

  return async (messages, config) => {
    const runStartedAt = performance.now();
    const { externalId } = await config.initialize();
    const existingRunConfig = config.runConfig ?? {};
    const existingConfigurable = existingRunConfig.configurable ?? {};

    const response = await baseStream(messages, {
      ...config,
      runConfig: {
        ...existingRunConfig,
        configurable: {
          ...existingConfigurable,
          xai_thread_id: externalId,
        },
      },
      initialize: async () => ({ externalId, threadId: externalId }),
    });

    return (async function* () {
      let finalMessageId = null;
      try {
        for await (const chunk of response) {
          if (chunk.event === "custom") {
            // Agent step events are not shown; the trace comes from the message parts.
            continue;
          } else if (isInternalAgentMessage(chunk)) {
            // Internal LLM calls return structured JSON for agent use only.
            // Never expose them as assistant messages.
            continue;
          } else {
            // The last assistant message seen is the run's final answer.
            finalMessageId = getAssistantMessageId(chunk) ?? finalMessageId;
            yield chunk;
          }
        }
      } finally {
        setRunDuration(finalMessageId, performance.now() - runStartedAt);
      }
    })();
  };
}

const stream = createStreamWithStepCapture();

// LangGraph thread IDs are UUID v4
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/**
 * Runtime hook that bridges AssistantUI to LangGraph Server.
 *
 * Uses unstable_threadListAdapter so that AssistantUI owns the thread list
 * lifecycle. This ensures the `load` callback receives a valid externalId
 * (already resolved from the list response) before it first runs, fixing
 * the race condition that prevented historical threads from loading.
 */
export function useXAIRuntime() {
  const adapter = useMemo(() => ({
    list: async () => {
      try {
        const result = await client.threads.search({ limit: 50 });
        const items = Array.isArray(result) ? result : result?.threads ?? [];
        return {
          threads: items
            .sort((a, b) => new Date(b.created_at) - new Date(a.created_at))
            .map((t) => ({
              status: "regular",
              remoteId: t.thread_id,
              externalId: t.thread_id,
              title: t.metadata?.title ?? null,
            })),
        };
      } catch {
        return { threads: [] };
      }
    },

    initialize: async (remoteId) => {
      if (remoteId && UUID_RE.test(remoteId)) {
        return { remoteId, externalId: remoteId };
      }
      const thread = await client.threads.create();
      return { remoteId: thread.thread_id, externalId: thread.thread_id };
    },

    rename: async (remoteId, newTitle) => {
      await client.threads.update(remoteId, { metadata: { title: newTitle } });
    },

    archive: () => Promise.resolve(),
    unarchive: () => Promise.resolve(),

    delete: async (remoteId) => {
      await deleteThreadInstance(remoteId);
      await client.threads.delete(remoteId);
    },

    generateTitle: async (remoteId, messages) => {
      try {
        const response = await fetch("/api/title", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ messages }),
        });
        if (response.ok) {
          const { title } = await response.json();
          // Persist to LangGraph metadata so sidebar picks it up
          await client.threads.update(remoteId, { metadata: { title } });
          return createAssistantStream((controller) => {
            controller.appendText(title);
          });
        }
      } catch {}
      return createAssistantStream(() => {});
    },

    fetch: async (remoteId) => {
      const thread = await client.threads.get(remoteId);
      return {
        status: "regular",
        remoteId: thread.thread_id,
        externalId: thread.thread_id,
        title: thread.metadata?.title ?? null,
      };
    },
  }), []);

  const runtime = useLangGraphRuntime({
    unstable_threadListAdapter: adapter,
    load: async (id) => {
      try {
        const state = await client.threads.getState(id);
        const messages = state?.values?.messages ?? [];
        return { messages };
      } catch {
        return { messages: [] };
      }
    },
    stream,
  });

  return runtime;
}
