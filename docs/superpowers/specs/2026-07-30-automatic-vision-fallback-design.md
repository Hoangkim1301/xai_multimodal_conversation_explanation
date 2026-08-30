# Automatic Vision Fallback Design

## Goal

Remove the manually configured `LLM_SUPPORTS_VISION` flag. When a chat owns an
image attachment, the conversational LLM should receive it automatically.

## Runtime Behavior

- Without an attachment, invoke the LLM with text messages exactly as today.
- With an attachment, first invoke the LLM with text plus the active chat image.
- If the provider rejects multimodal input, retry that invocation once with the
  original text-only messages.
- The retry must not affect image-XAI tools: explicit prediction or explanation
  requests continue to receive the server-owned `instance_id`.
- The text-only retry should tell the LLM that an image is attached but could
  not be inspected, preventing the false claim that no image was uploaded.

## Scope

- Remove `llm_supports_vision` from backend settings and `.env.example`.
- Replace the conditional image-enrichment helper with automatic enrichment.
- Add a narrowly classified multimodal-unsupported error fallback around both
  supported LLM invocation paths.
- Do not retry unrelated authentication, network, rate-limit, or model errors.
- Preserve per-chat ownership and latest-upload-wins behavior.

## Tests

- An active attachment is enriched without a capability setting.
- No attachment leaves messages unchanged.
- A recognized multimodal-unsupported error retries once with text-only
  attachment metadata.
- Other invocation errors propagate without retry.
- Existing thread isolation and image-tool injection tests remain passing.
