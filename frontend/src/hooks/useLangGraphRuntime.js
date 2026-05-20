import {
  unstable_createLangGraphStream,
  useLangGraphRuntime,
} from "@assistant-ui/react-langgraph";
import { client } from "../lib/langgraph";

/**
 * Builds the stream callback using the official assistant-ui helper.
 * Handles abort signals and defaults onDisconnect to "cancel".
 * The assistantId "xai_agent" must match the key in langgraph.json.
 */
const stream = unstable_createLangGraphStream({
  client,
  assistantId: "xai_agent",
  streamMode: ["messages", "updates"],
});

/**
 * Runtime hook that bridges AssistantUI to LangGraph Server.
 *
 * - `create`: called once per new conversation — creates a thread on
 *   LangGraph Server and returns its thread_id as `externalId`.
 * - `stream`: called on every user message send — streams the response
 *   from the graph back to AssistantUI token-by-token.
 *
 * Thread ID is managed entirely by LangGraph Server; it is not stored in
 * frontend state. A new thread is created on each page load (M0 behaviour).
 * Thread persistence across browser sessions is addressed in Milestone 1.
 */
export function useXAIRuntime() {
  const runtime = useLangGraphRuntime({
    create: async () => {
      const thread = await client.threads.create();
      return { externalId: thread.thread_id };
    },
    stream,
  });

  return runtime;
}
