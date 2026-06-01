import { useMemo } from "react";
import {
  unstable_createLangGraphStream,
  useLangGraphRuntime,
} from "@assistant-ui/react-langgraph";
import { client } from "../lib/langgraph";

/**
 * Builds the stream callback using the official assistant-ui helper, wrapped
 * to intercept custom `thread_title` events emitted by the backend's
 * generate_title node. When received, the title is persisted to thread
 * metadata via client.threads.update().
 */
function createStreamWithThreadTitleCapture() {
  const baseStream = unstable_createLangGraphStream({
    client,
    assistantId: "xai_agent",
    streamMode: ["messages", "updates", "custom"],
  });

  return async (messages, config) => {
    const { externalId } = await config.initialize();

    const response = await baseStream(messages, {
      ...config,
      initialize: async () => ({ externalId, threadId: externalId }),
    });

    return (async function* () {
      for await (const chunk of response) {
        if (
          chunk.event === "custom" &&
          chunk.data?.ns === "thread_title" &&
          externalId
        ) {
          const title = chunk.data.data?.title;
          if (title) {
            try {
              await client.threads.update(externalId, {
                metadata: { title },
              });
            } catch {
              // Best-effort — title should not block the conversation
            }
            // Don't yield — consumed here so it doesn't trigger console.warn
          } else {
            yield chunk;
          }
        } else {
          yield chunk;
        }
      }
    })();
  };
}

const stream = createStreamWithThreadTitleCapture();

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
      // If remoteId is a LangGraph UUID (from list()), use it directly.
      // Otherwise (AssistantUI-generated ID for a brand-new thread), create one.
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
      await client.threads.delete(remoteId);
    },

    generateTitle: () => Promise.resolve(new ReadableStream()),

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
