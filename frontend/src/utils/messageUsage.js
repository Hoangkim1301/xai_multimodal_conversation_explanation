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

/** `[messageId, tokens]` for each message with usage. Messages without an id are skipped. */
export function usageFromMessages(messages) {
  if (!Array.isArray(messages)) return [];
  return messages.flatMap((message) => {
    const tokens = messageTokens(message);
    return typeof message?.id === "string" && tokens ? [[message.id, tokens]] : [];
  });
}

/**
 * Usage carried by one stream chunk: a `messages` tuple `[message, metadata]`, or an `updates`
 * object `{ node: { messages: [...] } }` (also nested by subgraph).
 */
export function usageFromChunk(chunk) {
  const event = chunk?.event;
  if (typeof event !== "string") return [];
  if (event.startsWith("messages")) {
    return usageFromMessages(Array.isArray(chunk.data) ? [chunk.data[0]] : []);
  }
  if (event.startsWith("updates") && chunk.data && typeof chunk.data === "object") {
    return Object.values(chunk.data).flatMap((update) => usageFromMessages(update?.messages));
  }
  return [];
}

/** Tokens of the newest message in `ids` (oldest first) that has a known count, else 0. */
export function latestTokens(ids, tokensById) {
  for (let i = ids.length - 1; i >= 0; i -= 1) {
    const tokens = tokensById.get(ids[i]);
    if (tokens) return tokens;
  }
  return 0;
}
