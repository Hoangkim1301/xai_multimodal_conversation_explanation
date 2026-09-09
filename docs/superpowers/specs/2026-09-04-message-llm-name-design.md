# Per-message conversational LLM name

## Goal

Show the configured conversational LLM name beside the Copy action for every
assistant response, while preserving the exact model used when that response
was generated. If `AGENT_MODEL` changes during a chat, previously persisted
messages must keep their original name.

## Design

At each assistant-message creation boundary, copy `settings.agent_model` into
the LangChain `AIMessage` metadata as `additional_kwargs.metadata.llm_name`.
AssistantUI's LangGraph converter maps this nested metadata object to the
message's custom metadata. This is
message-local persisted data, not a live read of settings during rendering.
The normal LLM response and deterministic clarification/fallback responses use
the same helper so every new assistant message receives the field. Existing
messages without the field remain valid and simply do not show a label.

The frontend replaces the default assistant action-bar placement with a small
wrapper that reads the current message's metadata and renders `LLM: <name>`
next to the existing Copy button. The label is informational, is not part of
message text, and therefore is not copied with the answer.

## Compatibility and failure behavior

- The custom metadata key is `llm_name` and the value is the exact configured
  `AGENT_MODEL` string.
- Changing configuration affects only messages generated afterward.
- Missing metadata is handled gracefully for old threads.
- Tool-call messages and user messages are not labeled as assistant answers.

## Verification

- Backend unit tests assert normal and clarification responses carry the model
  name captured at creation time.
- A regression test changes the mocked setting between messages and verifies
  each message retains its own value.
- Frontend build verifies the custom action-bar integration.
- `git diff --check` verifies patch formatting.
