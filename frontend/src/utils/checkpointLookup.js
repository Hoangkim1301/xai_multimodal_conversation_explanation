/**
 * Picks the LangGraph checkpoint an edit or regenerate forks from.
 *
 * `history` is the output of `client.threads.getHistory`, newest state first. The fork point is the
 * newest state whose messages are exactly the kept prefix `parentMessages`: same length, and the same
 * id at every index. Returns that state's checkpoint id, or null when no state matches (the runtime
 * then sends the run without a checkpoint).
 *
 * Pure, so it can be unit-tested without a server.
 */
export function findForkCheckpointId(history, parentMessages) {
  for (const state of history ?? []) {
    const stateMessages = state?.values?.messages;
    if (!Array.isArray(stateMessages) || stateMessages.length !== parentMessages.length) continue;

    const isMatch = parentMessages.every(
      (message, index) =>
        typeof message?.id === "string" && message.id === stateMessages[index]?.id,
    );
    if (isMatch) return state.checkpoint?.checkpoint_id ?? null;
  }
  return null;
}
