# Attachment-Aware Model Routing Design

## Goal

Treat a chat image attachment as optional user context, not as proof that every
prediction request targets an image XAI model. Keep model routing per turn and
preserve the selected model ID injected into tool calls before execution.

## Routing Contract

### No attachment

Route using the user request and registered-model catalog exactly as normal.
Tabular and text prediction calls must remain valid; `get_prediction` is a
shared cross-modality tool and must never be categorised as image-only.

### Attachment with image-XAI intent

When the user explicitly asks to predict, classify, or explain the attached
image, select a compatible registered image XAI model. Inject the thread's
image instance ID into the selected image tool call. This does not require a
vision-capable conversational LLM because the selected XAI model processes the
image directly.

### Attachment as supporting context

When the attachment is a screenshot, chart, or other supplementary evidence,
do not select an image XAI model only because an attachment exists.

If the configured conversational LLM supports vision, provide the attachment
as multimodal message content so it can interpret the supporting context. Tool
selection remains based on the user request.

If it does not support vision, state that it cannot inspect the attachment and
ask the user to supply the relevant text or details. An explicit image-XAI
request remains an exception and must still execute directly.

### Attachment with ambiguous intent

Ask whether the user wants an image-model prediction/explanation or help
interpreting the attachment. Do not infer image-XAI intent solely from the
attachment.

## Backend Changes

- Separate image-only tools from tools that support image input. `get_prediction`
  and `get_local_explanation` need modality checks only after image-XAI intent
  and image-model selection are established.
- Keep the existing selected-model validation: reject unknown IDs and multiple
  model IDs in one turn, and inject exactly one validated ID before `ToolNode`
  execution.
- Keep thread attachment injection restricted to image-model executions.
- Add a configuration-backed LLM vision-capability flag. The flag controls
  conversational image understanding only; it must not gate direct image XAI.

## Error Handling

- A tabular or text model selected for `get_prediction` must execute normally
  even if image-capable tools share that function name.
- A selected image model without a chat attachment must ask the user to attach
  an image.
- A non-vision LLM with a non-XAI image request must state the limitation and
  request textual details.
- Ambiguous attachment intent produces one concise clarification, not a
  cancelled tool result.

## Tests

- Regression: a tabular `get_prediction` call with an explicit tabular model ID
  routes and executes rather than returning routing failure or cancellation.
- Image XAI: a selected image model receives the active thread attachment and
  executes without requiring conversational vision support.
- Supporting attachment: an attachment alone does not change a text/tabular
  tool call into an image-model request.
- Non-vision handling: an attachment-only interpretation request returns the
  capability clarification and does not call an image XAI tool.
