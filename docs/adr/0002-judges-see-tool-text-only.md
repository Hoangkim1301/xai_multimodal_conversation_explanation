# 0002. Judges see tool text only

Status: accepted (2026-11-11)

## Context

Judge input is the experiment root observation, which carries the full transcript, including tool results. Image tool results can hold base64 payloads, and `expected_output` exists only in prompt experiments.

## Decision

- Image attachments and image payloads (base64, data URIs) never reach a judge. `neutralize_media` in `run.py` replaces them before the task output is returned.
- No judge may depend on `expected_output`.
- Judges receive tool descriptions, call arguments and the model catalog as evidence, never the system prompt.

## Consequences

- Judges cannot assess image content directly; they judge the text the tools returned.
- Any new judge that needs expected output belongs to a different mechanism than the native evaluators.
