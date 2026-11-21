# 0004. Gate releases manually; Langfuse server pinned at 4.77.0

Status: accepted (2026-11-12)

## Context

The Langfuse server is bound to `127.0.0.1`. An experiment also needs the backend, the agent and the university LLM. GitHub-hosted runners cannot reach any of them.

## Decision

- No CI gate for the Langfuse experiments. Releases are gated manually with `simxai-langfuse-eval report`.
- The local Langfuse server stays at 4.77.0. Upgrading to 4.78.0 is a separate, later step.
- A self-hosted runner that can reach all four services would reopen the question (`langfuse/experiment-action`, pinned to a release tag, with committed thresholds).

## Consequences

- The release verdict depends on someone running and reading the report.
- Details of the decision are in `langfuse_eval/judges/README.md` (Task 10 section).
