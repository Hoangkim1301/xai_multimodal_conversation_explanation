# Stream Agent Reasoning Design

## Goal

Show provider-emitted reasoning deltas in the existing AssistantUI reasoning block before the agent response is complete.

## Minimal design

Use LangGraph's existing `messages` stream. Keep the agent graph and tool execution structure unchanged. The agent model invocation will receive the graph `RunnableConfig` so LangGraph can observe and forward model message chunks. The existing frontend runtime already requests `messages` events and the existing reasoning renderer remains the consumer.

Tool execution remains non-streaming: `ToolNode.invoke()` is unchanged, so tool results continue to arrive as completed results.

## Data flow

```text
provider reasoning delta
  -> LangChain model invocation
  -> LangGraph messages stream
  -> existing AssistantUI LangGraph runtime
  -> existing reasoning part renderer
```

The final `AIMessage` remains normalized and returned to graph state as before. No custom event schema, provider-specific frontend accumulator, or graph topology change is planned.

## Constraints

- Stream only the agent model output.
- Do not re-enable tool-result streaming.
- Preserve tool-call accumulation and routing.
- If the configured provider does not expose reasoning deltas, retain the existing completed reasoning behavior.

## Verification

- Add a focused backend test proving the agent model receives the LangGraph config needed for streaming.
- Run the focused backend agent tests.
- Build the frontend to verify the existing stream consumer remains compatible.
