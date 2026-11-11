/**
 * Wraps the LangGraph SDK client so every `runs.stream` call carries the run
 * context `{ thread_id }`. The backend reads it as `runtime.context.thread_id`
 * to find the chat's image attachment.
 *
 * `unstable_createLangGraphStream` forwards only `config`, never `context`, so the
 * context is added here, where the thread id is the first argument. Only `runs.stream`
 * is wrapped because that is the one method the helper uses.
 *
 * LangGraph Server rejects a run that sets both `config.configurable` and `context`;
 * do not set `runConfig.configurable` on the runtime.
 *
 * It also sets run metadata `langfuse_session_id` to the thread id, so Langfuse groups
 * each chat conversation into one session (the documented LangChain/LangGraph key).
 */
export function withThreadContext(client) {
  return {
    runs: {
      stream: (threadId, assistantId, payload) =>
        client.runs.stream(threadId, assistantId, {
          ...payload,
          context: { thread_id: threadId },
          metadata: {
            ...payload?.metadata,
            langfuse_session_id: threadId,
          },
        }),
    },
  };
}
