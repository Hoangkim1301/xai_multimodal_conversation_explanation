import { useMemo } from "react";
import { CompositeAttachmentAdapter } from "@assistant-ui/react";
import {
  unstable_createLangGraphStream,
  useLangGraphRuntime,
} from "@assistant-ui/react-langgraph";
import { createAssistantStream } from "assistant-stream";
import { client } from "../lib/langgraph";
import { recordContextTokens } from "../lib/contextUsage";
import { recordMessageModels } from "../lib/messageModel";
import { setRunDuration } from "../lib/runDuration";
import { deleteThreadInstance, threadInstanceItemContentUrl, uploadInstance } from "../services/api";
import {
  createImageAttachmentAdapter,
  resolvePendingImageUploads,
} from "../utils/imageAttachmentAdapter";
import { findForkCheckpointId } from "../utils/checkpointLookup";
import { isInternalAgentMessage } from "../utils/isInternalAgentMessage";
import {
  messagesFromChunk,
  modelsFromMessages,
  usageFromChunk,
  usageFromMessages,
} from "../utils/messageUsage";
import { withThreadContext } from "../utils/threadContextClient";

/**
 * Newest states read when looking for an edit's fork point. Each turn writes several checkpoints
 * (one per graph step), so the default history page of 10 misses older turns of a long chat.
 */
const CHECKPOINT_HISTORY_LIMIT = 500;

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
function createStreamWithStepCapture(pendingFilesMap) {
  const baseStream = unstable_createLangGraphStream({
    // Adds the run context `{ thread_id }` that the backend reads from `runtime.context`.
    // Note: LangGraph Server rejects a run that sets both `context` and `config.configurable`,
    // so do not inject `runConfig.configurable` here.
    client: withThreadContext(client),
    assistantId: "xai_agent",
    streamMode: ["messages", "updates", "custom"],
    // The agent runs as a subgraph node; without this its token messages are not streamed.
    streamSubgraphs: true,
  });

  return async (messages, config) => {
    const runStartedAt = performance.now();
    const resolvedMessages = await resolvePendingImageUploads(
      messages,
      pendingFilesMap,
      config.initialize,
      uploadInstance,
      threadInstanceItemContentUrl,
    );
    const response = await baseStream(resolvedMessages, config);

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
            // Token counts the server reports per model call feed the composer's context ring.
            recordContextTokens(usageFromChunk(chunk));
            recordMessageModels(modelsFromMessages(messagesFromChunk(chunk)));
            yield chunk;
          }
        }
      } finally {
        setRunDuration(finalMessageId, performance.now() - runStartedAt);
      }
    })();
  };
}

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
export function useXAIRuntime({ documentAdapter = null } = {}) {
  const pendingFilesMap = useMemo(() => new Map(), []);
  // Documents are added only when the RAG UI is loaded; with RAG off this is the image adapter alone.
  const attachmentsAdapter = useMemo(() => {
    const imageAdapter = createImageAttachmentAdapter(pendingFilesMap);
    return documentAdapter
      ? new CompositeAttachmentAdapter([imageAdapter, documentAdapter])
      : imageAdapter;
  }, [pendingFilesMap, documentAdapter]);
  const stream = useMemo(() => createStreamWithStepCapture(pendingFilesMap), [pendingFilesMap]);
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
    adapters: {
      attachments: attachmentsAdapter,
    },
    load: async (id) => {
      try {
        const state = await client.threads.getState(id);
        const messages = state?.values?.messages ?? [];
        recordContextTokens(usageFromMessages(messages));
        recordMessageModels(modelsFromMessages(messages));
        // Pending interrupts (tool approvals, L2T confirm) so a reloaded thread still asks.
        const interrupts = (state?.tasks ?? []).flatMap((task) => task.interrupts ?? []);
        return { messages, interrupts };
      } catch {
        return { messages: [] };
      }
    },
    stream,
    // Enables the stock Edit and Reload actions. Without it the runtime shows no edit or reload
    // buttons, because truncating the client list without forking the server state would be wrong.
    // The id returned here reaches `stream` as `config.checkpointId` and is forwarded to the run.
    getCheckpointId: async (threadId, parentMessages) => {
      const history = await client.threads.getHistory(threadId, {
        limit: CHECKPOINT_HISTORY_LIMIT,
        select: ["values.messages", "checkpoint"],
      });
      return findForkCheckpointId(history, parentMessages);
    },
    // Without this the runtime has no `onCancel`, so the composer's Stop button does nothing.
    // Cancelling aborts the stream; the SDK's `onDisconnect: "cancel"` then cancels the run.
    unstable_allowCancellation: true,
  });

  return runtime;
}
