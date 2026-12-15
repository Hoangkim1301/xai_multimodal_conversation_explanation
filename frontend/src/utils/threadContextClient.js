import { scopeForThread } from "../lib/modelScope.js";
import { getSelectedLlm } from "../lib/selectedLlm.js";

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
 * The context also carries `available_model_ids` when the user limited the models the agent may
 * use (an empty list turns every model off); without a limit the key is left out, so every
 * registered model is available. The scope is chosen before a chat's first message and fixed
 * for that chat (`lib/modelScope.js`).
 *
 * `llm_model` is the chat model picked in the composer (`lib/selectedLlm.js`); the key is left
 * out until the user picks one, so the backend uses its configured model. It is read on every
 * run, so it can change mid-chat.
 *
 * It also sets run metadata `langfuse_session_id` to the thread id, so Langfuse groups
 * each chat conversation into one session (the documented LangChain/LangGraph key).
 */
export function withThreadContext(client) {
  return {
    runs: {
      stream: (threadId, assistantId, payload) => {
        const scope = scopeForThread(threadId);
        const llmModel = getSelectedLlm();
        return client.runs.stream(threadId, assistantId, {
          ...payload,
          context: {
            thread_id: threadId,
            ...(scope === null ? {} : { available_model_ids: scope }),
            ...(llmModel ? { llm_model: llmModel } : {}),
          },
          metadata: {
            ...payload?.metadata,
            langfuse_session_id: threadId,
          },
        });
      },
    },
  };
}
