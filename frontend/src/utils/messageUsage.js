/**
 * Token counts the LLM server reports for each model call, read from LangChain's
 * `usage_metadata` on AI messages. One call's total (prompt + answer) is the size of the
 * conversation at that point, so the newest call is "context used". Sums over calls would
 * count the history again on every call.
 */

/** Tokens of one AI message, or null when the server sent no usage. */
export function messageTokens(message) {
  const usage = message?.usage_metadata;
  if (!usage || typeof usage !== "object") return null;
  const total = Number.isFinite(usage.total_tokens)
    ? usage.total_tokens
    : (usage.input_tokens ?? 0) + (usage.output_tokens ?? 0);
  return total > 0 ? total : null;
}

/**
 * `[messageId, { tokens, system?, tools? }]` for each message with usage. `system` and `tools`
 * are the backend estimates (`additional_kwargs.context_split`, only on the finished message);
 * the messages share is what is left of `tokens`. Messages without an id are skipped.
 */
export function usageFromMessages(messages) {
  if (!Array.isArray(messages)) return [];
  return messages.flatMap((message) => {
    const tokens = messageTokens(message);
    if (typeof message?.id !== "string" || !tokens) return [];
    const split = message.additional_kwargs?.context_split;
    const usage = { tokens };
    if (Number.isFinite(split?.system)) usage.system = split.system;
    if (Number.isFinite(split?.tools)) usage.tools = split.tools;
    return [[message.id, usage]];
  });
}

/**
 * `[messageId, modelName]` for each AI message that names its model. `llm_model` is set by the
 * backend; `response_metadata.model_name` is the server's own name, kept for older chats.
 */
export function modelsFromMessages(messages) {
  if (!Array.isArray(messages)) return [];
  return messages.flatMap((message) => {
    const model =
      message?.additional_kwargs?.llm_model ?? message?.response_metadata?.model_name;
    return typeof message?.id === "string" && typeof model === "string" && model
      ? [[message.id, model]]
      : [];
  });
}

/**
 * Messages carried by one stream chunk: a `messages` tuple `[message, metadata]`, or an
 * `updates` object `{ node: { messages: [...] } }` (also nested by subgraph).
 */
export function messagesFromChunk(chunk) {
  const event = chunk?.event;
  if (typeof event !== "string") return [];
  if (event.startsWith("messages")) {
    return Array.isArray(chunk.data) ? [chunk.data[0]] : [];
  }
  if (event.startsWith("updates") && chunk.data && typeof chunk.data === "object") {
    return Object.values(chunk.data).flatMap((update) =>
      Array.isArray(update?.messages) ? update.messages : [],
    );
  }
  return [];
}

/** Usage carried by one stream chunk. */
export function usageFromChunk(chunk) {
  return usageFromMessages(messagesFromChunk(chunk));
}

/**
 * The newest message in `ids` (oldest first) with a known count, as
 * `{ tokens, system, tools, messages }`. `system` and `tools` are estimates, cut so they never
 * exceed `tokens`; `messages` is the rest. All zero when nothing is known.
 */
export function latestUsage(ids, usageById) {
  for (let i = ids.length - 1; i >= 0; i -= 1) {
    const usage = usageById.get(ids[i]);
    if (!usage?.tokens) continue;
    const system = Math.min(usage.system ?? 0, usage.tokens);
    const tools = Math.min(usage.tools ?? 0, usage.tokens - system);
    return { tokens: usage.tokens, system, tools, messages: usage.tokens - system - tools };
  }
  return { tokens: 0, system: 0, tools: 0, messages: 0 };
}
