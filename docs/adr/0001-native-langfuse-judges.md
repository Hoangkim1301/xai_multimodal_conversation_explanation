# 0001. Use native Langfuse judges, not a client-side judge

Status: accepted (2026-11-11)

## Context

The first Langfuse evaluation design (spec sections 7 and 8) planned a client-side judge, a rubric runner, claim extraction and a custom release gate, all written in `langfuse_eval/`.

## Decision

Quality judges are Langfuse-native evaluators, executed by the Langfuse worker through the `simxai-judge` LLM connection. Their prompt sources live in `langfuse_eval/judges/*.md`. We build only what Langfuse lacks: the payload guard on the task output, verdict normalization, pass^k and the per-model comparison (`langfuse_eval/src/langfuse_eval/report.py`). The deterministic code scores stay in-process.

## Consequences

- The UI evaluators and the prompt files must be kept in sync by hand. The prompt files are the source of record.
- The in-process judges (`run --inprocess-judge`) exist as a second path with fuller evidence (see `langfuse_eval/judges/README.md`).
- Calibration decisions and numbers live in `langfuse_eval/judges/README.md`.
